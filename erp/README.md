# Jetson ERP — 원근 사진 24장 → 360° ERP 파노라마

과제: 864×648 사진 24장(순서·포즈·화각 미제공)으로 2048×1024 ERP PNG 한 장을 만든다.
Jetson Orin Nano Super 8GB, 세트당 300초 제한. 마감 2026-12-04.
점수 = 품질(PSNR 50 + LPIPS 50) × 0.8 + 속도 20. 기울기 5° 이상 또는 크기 오류는 0점.

이 폴더는 **로컬(노트북) 개발·검증 환경**과 진행 중인 구현이다.
로컬 통과가 **Jetson Orin Nano Super 호환성을 뜻하지 않는다.** (아래 "Jetson에서 별도로 확인할 항목" 참고)

## 진행 현황 (2026-11-20)

| 단계 | 내용 | 상태 |
|---|---|---|
| S0 | 환경 구성, 가중치, 오프라인 스모크 테스트, 공식 `score.py` 직접 호출 | 완료 |
| S1 | 포즈 기반 ERP 합성기 + 정답 포즈(상한)/공칭 슬롯(하한) 채점 | 완료 |
| S2 | SIFT 매칭 → 상대 회전·화각 → 슬롯 배정 → 번들 조정 → 수평 정렬 → 합성 | 완료 (평균 76.28점) |
| S3 | SuperPoint + LightGlue 로 교체해 비교 | 완료 (평균 87.08점, SIFT+배치보다 낮음) |
| S4a | 미등록(무늬 없는) 사진을 남은 슬롯 + 광도 정렬로 배치 | 완료 (SIFT 92.39점) |
| S4b | LightGlue 쌍 검증(인라이어 비율), SIFT+LightGlue 하이브리드 매칭 | 완료 (**93.06점**, 현재 최고) |
| S4c | 멀티밴드 블렌딩, 무늬 없는 사진 배치 정확도(t01) | 예정 |
| S6 | Jetson 이식, 시간·메모리 측정 | 미착수 |

S1은 포즈를 알려 주고 합성한 진단 기준선이고, **S2부터 입력 사진만으로 파노라마를 만든다.**

## S1 결과: 점수 상한/하한 (훈련 10세트, 공식 score.py, RTX 4060 Laptop)

각 칸은 `품질점수 (PSNR/LPIPS)`. 속도 점수는 포함하지 않았다.

| 세트 | 정답 포즈 + 정답 이득 | 정답 포즈 + 추정 이득 | 공칭 슬롯 + 추정 이득 |
|---|---|---|---|
| t01 | 89.85 (32.24/0.033) | 84.49 (30.16/0.034) | 28.60 (17.75/0.283) |
| t02 | 90.82 (32.65/0.033) | 91.26 (32.65/0.029) | 33.30 (19.75/0.286) |
| t03 | 97.68 (35.48/0.023) | 98.36 (41.63/0.016) | 25.14 (17.85/0.320) |
| t04 | 97.20 (36.61/0.028) | 97.79 (44.05/0.022) | 23.87 (19.98/0.386) |
| t05 | 97.71 (36.78/0.023) | 98.17 (42.17/0.018) | 24.82 (19.26/0.358) |
| t06 | 96.81 (35.39/0.032) | 97.92 (42.10/0.021) | 24.88 (17.38/0.311) |
| t07 | 95.70 (34.00/0.018) | 98.70 (37.28/0.013) | 16.02 (13.40/0.340) |
| t08 | 98.15 (36.86/0.018) | 98.65 (44.34/0.013) | 25.66 (18.77/0.338) |
| t09 | 97.22 (38.60/0.028) | 97.81 (45.91/0.022) | 38.75 (20.97/0.262) |
| t10 | 97.51 (34.89/0.022) | 98.55 (40.75/0.015) | 18.12 (16.01/0.344) |
| **평균** | **95.86** (35.35/0.026) | **96.17** (40.11/0.020) | **25.92** (18.11/0.323) |

- 정답 포즈 합성(상한 약 96점): `hidden/true_poses.json`의 포즈·화각으로 합성. **진단 전용**이며 제출 경로에서 쓸 수 없다.
  합성·블렌딩은 병목이 아니고, 점수는 포즈 추정 정확도에 달려 있다.
- 공칭 슬롯 합성(하한 약 26점): 촬영 패턴의 공칭 각도만 사용. **사진→슬롯 배정은 정답 순서를 썼으므로** 실제 하한은 더 낮을 수 있다.
  기울기 최댓값이 4.7°로 5° 제한에 근접한다 → 포즈 추정 없는 폴백은 위험하다.
- 추정 이득이 정답 이득보다 PSNR이 높게 나온 원인은 확인하지 않았다(비네팅 모델 차이, 포화 픽셀 처리 후보).
- 훈련 세트의 실제 화각은 72.08~76.65°.

재현:

```bash
.venv/bin/python run_baselines.py --variants gt_oracle gt_est nom_est --out runs
```

변형: `gt_oracle`, `gt_est`, `gt_nogain`, `nom_est`, `nom_est_mid`(화각 74.5° 고정). 세트당 score.py 채점이 약 70초 걸린다.
(`run_eval.py`는 같은 계정의 새 프로세스를 kill 하므로 쓰지 않는다.)

## S2 결과: SIFT 기반 전체 파이프라인 (훈련 10세트, 공식 score.py, RTX 4060 Laptop)

입력 사진 폴더만 읽는다(`hidden/` 미사용). 각 칸 의미는 S1 표와 같다.

| 세트 | 품질점수 | PSNR | LPIPS | 기울기 | 배치 | 화각 오차 | 시간 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| t01 | 34.60 | 10.99 | 0.154 | 0.19° | 20/24 | +0.004° | 9.1s |
| t02 | 37.59 | 12.26 | 0.124 | 1.11° | 20/24 | −0.006° | 5.6s |
| t03 | 98.07 | 39.23 | 0.019 | 0.58° | 24/24 | −0.002° | 6.3s |
| t04 | 97.14 | 37.99 | 0.029 | 0.56° | 24/24 | 0.000° | 7.7s |
| t05 | 70.97 | 25.21 | 0.046 | 0.89° | 22/24 | +0.009° | 5.4s |
| t06 | 67.18 | 23.85 | 0.049 | 0.34° | 23/24 | −0.001° | 6.9s |
| t07 | 63.19 | 22.14 | 0.047 | 0.73° | 23/24 | −0.051° | 12.2s |
| t08 | 98.36 | 41.28 | 0.016 | 1.05° | 24/24 | 0.000° | 6.9s |
| t09 | 97.68 | 42.94 | 0.023 | 0.43° | 24/24 | +0.001° | 5.8s |
| t10 | 98.04 | 37.89 | 0.020 | 0.98° | 24/24 | +0.002° | 8.0s |
| **평균** | **76.28** | **29.38** | **0.053** | 최대 1.11° | | | **7.4s** |

- 화각 추정 오차는 10세트 모두 0.05° 이내, 기울기는 최대 1.11°(5° 제한에 여유).
- 24장이 모두 배치된 5개 세트는 97~98점(정답 포즈 상한과 거의 같다).
- 점수를 깎는 요인은 **무늬 없는 사진(흰 벽·천장)이 배치되지 않아 생기는 구멍**이다. t01·t02는 4장이 빠져 34~38점.
- 시간은 노트북 GPU 기준 파이프라인 전체(SIFT, 매칭, RANSAC, BA, 합성)이며 Jetson 값이 아니다. 속도 점수는 포함하지 않았다.
- `slot_acc`(진단)는 t10만 낮았지만 점수는 98점이다. 수직축 회전은 채점이 허용하므로 문제로 보지 않았으나 원인은 확인하지 않았다.

### S2 이후 비교: 배치(S4a)와 매처 교체(S3)

같은 파이프라인에서 매처와 배치 유무만 바꿔 비교했다(훈련 10세트, 공식 채점 로직, 노트북 GPU).

| 세트 | S2 SIFT | SIFT + 배치 | SuperPoint+LightGlue + 배치 |
|---|:---:|:---:|:---:|
| t01 | 34.60 | 62.93 | **64.89** |
| t02 | 37.59 | 87.73 | **90.52** |
| t03 | 98.07 | 98.07 | **98.11** |
| t04 | **97.14** | **97.14** | 84.60 |
| t05 | 70.97 | **96.98** | 93.09 |
| t06 | 67.18 | 97.55 | **97.56** |
| t07 | 63.19 | **89.38** | 62.24 |
| t08 | **98.36** | **98.36** | 85.13 |
| t09 | **97.68** | **97.68** | 96.59 |
| t10 | **98.04** | **98.04** | 98.03 |
| **평균 점수** | 76.28 | **92.39** | 87.08 |
| PSNR / LPIPS | 29.38 / 0.053 | **36.28 / 0.032** | 32.75 / 0.041 |
| 최대 기울기 | 1.11° | 1.11° | 1.03° |
| 세트당 시간 (최악) | 7.4s (12.2) | 8.2s (13.5) | 11.9s (16.6) |

- **배치(S4a)가 가장 큰 개선**이다(+16점). 등록하지 못한 사진을, 등록된 사진 합성 ERP와의 NCC 광도 정렬로 남은 슬롯 후보 중에서 배치한다
  (`erp_pano/place.py`). 특징점이 5개뿐인 사진은 슬롯이 서로 바뀌기도 한다(t01).
- **SuperPoint+LightGlue는 SIFT보다 낮다(87.08 vs 92.39).** 등록 사진은 더 많고(평균 23.3 vs 22.8장) t01·t02는 더 좋지만,
  t04·t07·t08에서 잘못된 매칭 쌍이 섞여 낮다. 제거된 불량 간선이 LightGlue는 t05 18개, t07 33개, t08 11개, SIFT는 t07 3개뿐이다.
  원인은 쌍 검증이 약한 것으로 추정하며 확인은 안 했다. 모델 파인튜닝은 하지 않았고, 병목이 모델로 확인될 때만 검토한다.
- **BA 발산 수정**: 처음 LightGlue는 t05·t07·t08에서 번들 조정이 발산(화각이 상한 79°에 붙음)해 평균 79.31이었다.
  카메라 뒤 투영 점의 잔차 상한(z 클램프)과 BA 후 재투영 오차 4px 초과 간선 제거 + 재최적화로 고쳤다(수정 후 87.08).
- 결과 폴더: `runs/s4b/`(SIFT+배치, 현재 최고), `runs/s3b/`(LightGlue+배치), `runs/s2/`(배치 없음).
  수정 전 `runs/s4a/`, `runs/s3/`는 용량 때문에 이미지는 저장소에서 뺐다(요약 JSON만 유지).

### 쌍 검증 강화와 하이브리드 매칭 (S4b)

| 세트 | SIFT+배치 | LG(비율 검증 전) | LG+비율검증 | **하이브리드** |
|---|:---:|:---:|:---:|:---:|
| t01 | 62.93 | 64.89 | 64.89 | 64.83 |
| t02 | 87.73 | 90.52 | 90.52 | 90.59 |
| t03 | 98.07 | 98.11 | 98.11 | 98.09 |
| t04 | 97.14 | 84.60 | 84.60 | **97.33** |
| t05 | 96.98 | 93.09 | 98.03 | 98.02 |
| t06 | 97.55 | 97.56 | 97.56 | 97.56 |
| t07 | 89.38 | 62.24 | **90.80** | 90.00 |
| t08 | 98.36 | 85.13 | 98.37 | 98.39 |
| t09 | 97.68 | 96.59 | 96.59 | 97.70 |
| t10 | 98.04 | 98.03 | 98.03 | 98.05 |
| **평균 점수** | 92.39 | 87.08 | 91.75 | **93.06** |
| PSNR / LPIPS | 36.28 / 0.032 | 32.75 / 0.041 | 35.45 / 0.033 | **37.03 / 0.030** |
| 최대 기울기 | 1.11° | 1.03° | 1.05° | 1.05° |
| 세트당 시간 (최악) | 8.2s (13.5) | 11.9s (16.6) | 9.0s (11.0) | 12.2s (16.4) |

- **진단**(정답 포즈와 간선별 회전을 대조, `diag_edges.py`): 틀린 쌍은 인라이어 비율이 낮고(중앙 0.2 vs 맞는 쌍 0.9) 화면의 좁은 영역에 몰려 있다.
  인라이어 비율 ≥ 0.5 규칙으로 LightGlue의 틀린 간선이 12 → 2개가 되고 맞는 간선은 1개만 잃는다. SIFT는 맞는 간선도 비율이 낮아 **LightGlue에만 적용**한다.
  이것만으로 t05·t07·t08이 고쳐졌고 평균이 87.08 → 91.75가 됐다.
- **남은 격차(t04)**: 무늬 없는 천장 사진에서 SuperPoint가 특징점을 SIFT의 약 1/3(956 vs 3,184개)만 찾아, 그 사진의 광축 둘레 회전이 10° 틀렸다
  (`diag_poses.py`로 확인, 나머지 사진은 정확). SIFT는 같은 사진을 0.25° 정확도로 연결한다.
- **하이브리드**: 같은 쌍에 대해 SIFT 매칭과 LightGlue 매칭을 합쳐 하나의 RANSAC·BA에 넣는다(비율 검증 0.3). 사전학습 가중치 그대로이며 학습은 하지 않았다.
  t04가 84.60 → 97.33이 되고 평균 **93.06**으로 현재 최고다. 대가는 시간(SIFT와 LightGlue를 모두 돌려 평균 12.2s, 노트북 GPU 기준).
- 하이브리드의 이득은 평균 +0.7점으로 작다. 남은 큰 손실은 t01(64.8)과 t07(90.0), t02(90.6)의 무늬 없는 사진 배치다.
- 결과 폴더: `runs/s5h/`(하이브리드, 현재 최고), `runs/s3c/`(LightGlue+비율검증, 이미지는 저장소 제외).
- 실행: `.venv/bin/python run_s2.py --images <폴더> --out out.png --matcher hybrid` (`sift` / `lightglue` / `hybrid`).

### 채점 속도

공식 `score.py`는 세트당 약 40초다. 회전 탐색마다 `common.erp_dirs(W,H)`를 2,500회 이상 다시 계산하는 것이 병목이다.
`score_fast.py`는 원본을 수정하지 않고 이 함수만 캐시한 뒤 원본 `score.py`를 그대로 실행한다(약 20초).
10세트 모두 원본 채점값과 완전히 일치함을 확인했다. 개발용이며 **공식 제출 평가는 원본 `score.py`** 를 쓴다.

결과 이미지·채점 JSON(2048×1024 PNG, 10세트): [`runs/s2/`](runs/s2/). 제공 파노라마에서 만든 복원본이라 **비공개 저장소 전제**이며, 공개 전환 시 제거해야 한다.

실행:

```bash
.venv/bin/python run_s2.py --images <사진 폴더> --out <결과.png>   # 제출용 진입점
.venv/bin/python eval_s2.py --out runs/s2                          # 10세트 실행 + 공식 채점
```

파이프라인(`erp_pano/pipeline.py`): RootSIFT → GPU 쌍별 매칭(비율+상호) → 화각 격자 탐색 순수 회전 RANSAC
→ 최대 신장 트리 초기화 → 촬영 패턴 슬롯 배정(헝가리안)·중력 추정 → 번들 조정(회전+공통 화각+슬롯 prior)
→ 패턴 Procrustes 수평 정렬 → 이득 추정 → ERP 합성.

## 구현 모듈

- `erp_pano/geom.py`: 제공 `common.py` 기하 함수 재사용 (`data/Jetson ERP/common.py`).
- `erp_pano/render.py`: 포즈(cam→world)·화각으로 ERP 합성 (GPU `grid_sample`, 페더 블렌딩, 비네팅 보정, 겹침 기반 사진별 이득 추정). 합성 0.2~0.5초.
- `erp_pano/place.py`: 미등록 사진의 슬롯 후보 + 광도 정렬 배치.
- `erp_pano/pipeline.py`: S2 전체 파이프라인(SIFT 또는 SuperPoint+LightGlue) (제출 경로, `hidden/` 미사용).
- `run_baselines.py`: 진단용 합성 + 공식 score.py 채점. `hidden/`을 읽으므로 제출 추론 경로와 분리해야 한다.

## 계획과 문서

- 계획서: `/home/ssm/vision_ws/plans/jetson_erp_panorama_plan_20261120.md` (저장소 밖, 9절에 Codex 계획 평가 통합).
  단, 계획서의 "채점이 PSNR 중심"은 틀린 표현이다(PSNR/LPIPS 동등 배점). 정정 필요.
- 인계 메모: `../CLAUDE_HANDOFF.md`.
- 미확정: 속도 점수에서 품질 10점 미만 세트의 집계 방식(조교 문의 필요).

## 데이터 취급

- 제공 데이터(`data/`)는 챌린지 외 사용·외부 공개가 금지돼 있다. 저장소에는 올리지 않는다(`.gitignore`).
- 합성 결과 이미지(`runs/`)는 제공 데이터의 파생물이지만 **비공개 저장소 전제로** 저장소에 포함했다. 공개 전환 시 제거해야 한다.
- 팀 명단 XLSX는 개인정보라 외부에 올리지 않는다.

## 검증된 환경 (2026-11-20, 실측)

| 항목 | 값 |
|---|---|
| OS / Python | Linux 7.0.0-42-generic / 3.12.3 (프로젝트 전용 `.venv`) |
| GPU / 드라이버 | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB / 595.99.02 (nvidia-smi CUDA 13.2) |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 빌드), `cuda.is_available()=True` |
| torchvision / OpenCV | 0.26.0+cu128 / opencv-python-headless 5.1.0 (SIFT 포함) |
| 기타 | numpy 2.5.4, scipy 1.18.1, scikit-image 0.26.0, lpips 0.1.4, kornia 0.9.2 |
| LightGlue | 공식 저장소 `cvg/LightGlue` commit `5a650c44…` (2026-10-26), `pip install -e third_party/LightGlue` |

전체 버전은 `requirements.lock.txt` (`.venv`의 `pip freeze`, editable 제외).

## 디렉터리

```
erp/
  .venv/                      프로젝트 전용 가상환경 (시스템 Python 미변경)
  data/Jetson ERP/            제공 ZIP 해제본 (원본 ZIP은 ~/Downloads 에 그대로 유지)
  third_party/LightGlue/      공식 LightGlue 소스 (pinned commit)
  models/torch_home/hub/checkpoints/   사전학습 가중치 (TORCH_HOME 고정 경로)
  models/SHA256SUMS           가중치 해시
  smoke_test.py, run_smoke.sh 스모크 테스트
  smoke_result.json           마지막 실행 결과
  erp_pano/                   포즈 기반 ERP 합성기 (geom.py, render.py)
  run_baselines.py            정답/공칭 포즈 합성 + 공식 score.py 채점 (진단 전용)
  run_s2.py, eval_s2.py       제출용 진입점(--matcher sift|lightglue, --no_place) / 10세트 평가
  score_fast.py               원본 score.py 와 동일 결과의 빠른 래퍼(개발용)
  diag_edges.py, diag_poses.py 간선·포즈 오차를 정답과 대조하는 진단 도구(hidden/ 을 읽는 진단 전용)
  runs/                       합성 결과 이미지·채점 JSON (비공개 저장소 전제로 포함)
  requirements.lock.txt       버전 고정 목록
```

## 재현 절차

**자동**: 저장소 루트의 `setup.sh` 가 가상환경, PyTorch, 의존성, LightGlue, 가중치(SHA256 검증)를 한 번에 구성한다.

```bash
./setup.sh --data-zip ~/Downloads/"Jetson ERP-....zip" --smoke
```

**수동**(아래는 `setup.sh` 가 하는 일과 같다):

```bash
cd /home/ssm/On-Device_Assignment/erp
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install numpy scipy opencv-python-headless lpips scikit-image kornia
git clone https://github.com/cvg/LightGlue.git third_party/LightGlue
git -C third_party/LightGlue checkout 5a650c444718caffc2669dc0094cde908f42dd73
.venv/bin/pip install -e third_party/LightGlue
mkdir -p models/torch_home/hub/checkpoints && cd models/torch_home/hub/checkpoints
curl -fLO https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth
curl -fL -o superpoint_lightglue_v0-1_arxiv.pth https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth
curl -fLO https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
sha256sum -c ../../../SHA256SUMS
```

## 실행

```bash
./run_smoke.sh --offline
```

`--offline`은 `unshare -rn`으로 네트워크 네임스페이스를 분리해 인터넷 없이 실행한다.
`TORCH_HOME`을 `models/torch_home`으로 고정하므로 `~/.cache/torch`에 의존하지 않는다.
로딩된 가중치의 실제 경로는 결과 JSON에 기록된다. `./run_smoke.sh`(인자 없음)는 일반 실행.

## 모델·가중치 출처와 라이선스

| 파일 | 출처 | 크기 | 라이선스 |
|---|---|---|---|
| `superpoint_v1.pth` | github.com/cvg/LightGlue releases `v0.1_arxiv` (Magic Leap SuperPoint 가중치) | 5.2 MB | **SuperPoint 제한 라이선스**(Magic Leap, 비상업 연구용) — 코드와 가중치 모두 해당 |
| `superpoint_lightglue_v0-1_arxiv.pth` | 동일 릴리스 `superpoint_lightglue.pth` | 47.5 MB | Apache-2.0 (LightGlue 가중치) |
| `alexnet-owt-7be5be79.pth` | download.pytorch.org (torchvision AlexNet, LPIPS backbone) | 244 MB | torchvision 모델 가중치 (ImageNet 학습, BSD-3 코드). 파일명 해시 접두어와 SHA256 일치 확인 |

- LightGlue 코드: Apache-2.0. `lightglue/superpoint.py`는 SuperPoint의 제한 라이선스를 따른다 (저장소 README 명시).
- LPIPS 선형 가중치는 `lpips` pip 패키지에 포함돼 있다.
- SuperPoint 가중치 파일은 공식 체크섬이 공개돼 있지 않아 다운로드 후 해시만 기록했다 (`models/SHA256SUMS`). 외부 배포 시 라이선스를 별도로 확인할 것.

## 스모크 테스트 결과 (오프라인 실행, RTX 4060 Laptop, t01 세트)

| 테스트 | 결과 | 실측 |
|---|---|---|
| GPU tensor (2048² matmul) | PASS | 유한값 |
| OpenCV SIFT 24장 | PASS | 추출 0.61 s, 특징점 4/410/948 (최소/중앙/최대) |
| 겹침 쌍 선택 | 24장 전쌍 SIFT+RANSAC 인라이어 최다 쌍 `7008.jpg`–`7395.jpg` | 인라이어 235 |
| SuperPoint+LightGlue FP32 | PASS | 로딩 0.11 s, 쌍 추론 0.081 s(추출 2회+매칭), 매치 403(호모그래피 인라이어 391), 피크 GPU 687 MB |
| 출력 shape | keypoints `[1,865,2]`, descriptors `[1,865,256]`, scores `[1,865]`, matches `[403,2]` | 모두 유한값, 좌표는 이미지 범위 내 |
| SuperPoint+LightGlue FP16(autocast) | PASS | 쌍 추론 0.057 s, 매치 405(인라이어 395), 피크 497 MB |
| LPIPS(alex) | PASS | 동일 이미지 0.0, 다른 사진 0.6825, 로딩 0.35 s |

- 겹치지 않는 사진 쌍의 매칭 부족은 환경 오류로 판정하지 않는다. 겹침은 SIFT 인라이어(≥30)로 판정한 쌍만 사용한다.
- 위 시간은 워밍업 후 1회 측정값이며 데스크톱급 GPU 기준이다. Jetson 시간으로 환산할 수 없다.
- 입력은 `sets/t01/public/images`뿐이다. `hidden/`은 읽지 않는다.

## 발견한 사항

- **FP16**: `SuperPoint(...).half()`처럼 모델을 직접 half로 바꾸면 SuperPoint 디스크립터 샘플링(`grid_sample`)에서 dtype 불일치 오류가 난다. FP32 모델 + `torch.autocast`는 정상 동작한다. 공식 코드는 수정하지 않았다.
- `lpips`는 `torchvision` `pretrained` 인자 deprecation 경고를 낸다 (동작에는 영향 없음).
- `score.py` 전체 실행(정답 정렬 + PSNR/LPIPS)은 이번 범위가 아니라 실행하지 않았다. 필요한 의존성(`lpips`, `skimage`, `torch`, `scipy`, `cv2`)은 설치돼 있다.
- 제공 `run_eval.py`는 같은 계정의 새 프로세스를 SIGKILL하므로 실행하지 않았다.

## Jetson에서 별도로 확인할 항목 (미검증)

- JetPack/L4T 버전, 드라이버와 안내서의 CUDA 13 / `cu130` / `tensorrt-cu13` 설치 예시의 호환 여부 (aarch64 휠 존재 여부 포함).
- aarch64용 PyTorch GPU 빌드에서 `torch.cuda.is_available()`와 LightGlue/SuperPoint 추론 동작.
- 로딩 포함 실행 시간, 피크 메모리(8GB 통합 메모리 공유), 열·전력(MAXN SUPER) 상태.
- OpenCV(SIFT) aarch64 휠 설치.
- FP16 동작과 정확도, 필요 시에만 ONNX/TensorRT.
- 오프라인 상태에서 가중치 로딩 (이 문서의 `TORCH_HOME` 방식 재확인).
- 이번 범위에서 제외한 항목: ONNX/TensorRT 변환, 모델 학습, 전체 파노라마 파이프라인.
