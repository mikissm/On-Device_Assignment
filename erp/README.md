# Jetson ERP — 로컬 테스트 환경

원근 사진 24장 → 360° ERP 파노라마 과제의 **로컬(노트북) 개발·검증 환경**.
이 환경이 통과해도 **Jetson Orin Nano Super 호환성은 검증되지 않았다.** (아래 "Jetson 확인 항목" 참고)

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
  requirements.lock.txt       버전 고정 목록
```

## 재현 절차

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
