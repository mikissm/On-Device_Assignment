# Jetson ERP 실행 방법

**한 세트의 PNG를 만들 때는 `make run`, 훈련 10세트를 모두 실행하고 채점할 때는 `make eval`을 사용한다.** 모든 명령은 Jetson 터미널에서 실행한다.

## 최종 렌더링과 검증 (2026-12-03)

CUDA 최종 렌더링은 4096×2048에서 Keys bicubic(α=-0.75)으로 합성한 뒤 uint8 변환 후 OpenCV AREA로 2048×1024로 축소한다. 저해상도 배치·노출 추정은 기존 bilinear를 유지하며 CPU 폴백도 기존 2048×1024 bilinear 경로를 유지한다. 별도의 실험 환경변수 없이 적용된다.

Jetson 실제 C++ 전체 실행 출력에 공식 채점기를 적용한 훈련 10세트 평균은 **95.822 → 96.566점(+0.744)**이고 10개 모두 개선됐다. 같은 세트 쌍의 포즈·화각·슬롯 배정·등록/배치 수는 동일했다. 전체 명령 평균 시간은 **10.503 → 10.496초**지만 각 모드 1회이므로 속도 향상을 뜻하지 않는다. 별도 반복 렌더 측정에서는 약 **0.07초** 추가 비용이었다. 기존 t06 최초 실행은 TensorRT 오류 후 SIFT 폴백이 발생해 정상 경로 비교에는 성공한 재실행을 사용했다.

기존 개발용 외부 6개에서 동일 추정 포즈를 사용한 로컬 렌더 비교 평균은 +0.042점이고 mutianyu는 -0.10점이었다. 미사용 장면에서의 일반화는 아직 확정하지 않았다. 실측은 동일 연산을 사용하는 격리 실험 빌드에서 수행했으며, 이 커밋은 해당 CUDA 경로를 기본값으로 전환한다.

## 처음 실행할 때

팀 Jetson에서는 아래 명령으로 빌드하고 t01을 실행한다. 이 `c++` 폴더가 `cpp-tensorrt` 브랜치의 Git 작업 폴더다.

```sh
cd ~/On-Device_Assignment/c++
make -j2 build
make run
```

새로 클론할 때는 원하는 상위 폴더에서 아래 명령을 실행한 뒤 **로컬 파일 준비**를 진행한다. 클론한 폴더를 열면 바로 `Makefile`, `src/`, `include/`가 보인다.

```sh
git clone --single-branch --branch cpp-tensorrt https://github.com/mikissm/On-Device_Assignment.git erp-cpp
cd erp-cpp
```

<details>
<summary>로컬 파일 준비 · 새 Jetson 또는 새 체크아웃</summary>

교수님 배포본은 팀이 전달받은 원본으로 준비한다. 아래 경로는 모두 클론한 저장소의 루트 기준이다.

| 위치 | 준비할 파일 |
| --- | --- |
| `data/Jetson ERP/` | 교수님 원본 `run_eval.py`, `score.py`, `common.py`와 `sets/t01`~`sets/t10` |
| `models/torch_home/hub/checkpoints/` | `superpoint_v1.pth`, `superpoint_lightglue_v0-1_arxiv.pth`, `alexnet-owt-7be5be79.pth` |
| `third_party/LightGlue/` | LightGlue 소스와 라이선스. 사용한 커밋은 `5a650c444718caffc2669dc0094cde908f42dd73`이다. |
| `models/trt/` | `make models`가 대상 Jetson에서 엔진 10개와 제어 가중치를 생성한다. |

팀 Jetson에 준비된 파일을 새 체크아웃에 복사하려면 **새 체크아웃의 루트**에서 실행한다.

```sh
prepared='/home/robit-on/On-Device_Assignment/c++'
cp -a "$prepared/data" "$prepared/models" "$prepared/third_party" .
make -j2 build
make run
```

새 장치에서는 JetPack의 CUDA·TensorRT와 OpenCV 개발 헤더, CUDA용 PyTorch가 설치된 `ondevice` 환경을 준비한다. 아래 예시는 `main`을 별도로 받은 경로가 `~/On-Device_Assignment/python`이고, 그곳에서 환경 준비를 마친 경우다. 교수님 배포본을 위 표의 위치에 배치한 뒤 C++ 저장소 루트에서 실행한다. [main 브랜치의 Jetson 환경 준비 스크립트](https://github.com/mikissm/On-Device_Assignment/blob/main/setup_jetson.sh)

```sh
reference="$HOME/On-Device_Assignment/python/erp"
mkdir -p models/torch_home/hub/checkpoints third_party/LightGlue
cp -a "$reference/models/torch_home/hub/checkpoints/." models/torch_home/hub/checkpoints/
cp -a "$reference/third_party/LightGlue/lightglue" "$reference/third_party/LightGlue/LICENSE" "$reference/third_party/LightGlue/README.md" third_party/LightGlue/
make models
make -j2 build
make run
```

</details>

`make run`의 기본값은 **t01 한 세트**다. 준비된 `data/Jetson ERP/sets/t01/public/images/`의 JPG 24장을 읽고 **`runs/example/t01.png`**에 2048×1024 파노라마를 저장한다. 같은 명령을 다시 실행하면 해당 PNG를 교체한다.

## 10세트 전체를 공식 평가할 때

C++ 저장소 루트에서 다음 두 줄을 실행한다.

```sh
make eval
make summary
```

`make eval`은 t01부터 t10까지 차례로 추론하고 교수님 원본 `run_eval.py`와 `score.py`로 시간과 품질을 기록한다. 실행할 때마다 터미널에 새 결과 폴더가 표시된다. 그 안에 세트별 PNG·로그·채점 JSON과 전체 `summary.json`이 있다. `make summary`는 가장 최근에 완료된 공식 평가의 세트별 결과와 평균을 표시한다.

이 Jetson에서 전체 평가에는 채점까지 약 **16분**이 걸렸다. 공식 실행 시간은 모델 로딩부터 PNG 저장과 프로세스 종료까지이며 세트당 제한은 300초다. 실측 결과는 10/10 성공, 평균 10.53초, 품질 95.81점이다.

## 한 세트를 고르거나 저장한 PNG를 채점할 때

| 하고 싶은 일 | 실행 명령 | 결과 |
| --- | --- | --- |
| t03의 PNG 생성 | `make run SET=t03` | `runs/example/t03.png` |
| 방금 만든 t03 PNG 채점 | `make score SET=t03` | `runs/example/t03.score.json` |
| t03만 새로 실행해 시간·품질 공식 측정 | `make eval-one SET=t03` | `runs/official/` 아래 새 결과 폴더 |
| 이전 공식 평가 결과 다시 보기 | `make summary RESULT="runs/official/실행폴더"` | 지정한 실행의 세트별 결과와 평균 |

## 사진 폴더와 출력 경로를 직접 지정할 때

아래 예시는 t03의 사진을 사용한다. 직접 촬영한 JPG 24장을 처리하려면 `IMAGES`에 해당 폴더 경로를 넣는다. `DEBUG`를 지정하면 사진 배치, 단계별 시간, 실제 백엔드도 JSON으로 저장한다.

```sh
make run IMAGES="data/Jetson ERP/sets/t03/public/images" OUT="runs/custom/panorama.png" DEBUG="runs/custom/debug.json"
```

위에서 생성한 t03 PNG를 공식 채점기로 채점하는 명령이다. `SET`은 입력 사진에 해당하는 정답 세트로 지정한다.

```sh
make score SET=t03 OUT="runs/custom/panorama.png" SCORE_JSON="runs/custom/quality.json"
```

## 빌드와 모델 관리

| 필요한 작업 | 명령 |
| --- | --- |
| 명령 목록 확인 | `make help` |
| C++·CUDA 소스 변경 후 빌드 | `make -j2 build` |
| 모든 소스 강제 재빌드 | `make -B -j2 build` |
| 로컬 체크포인트에서 TensorRT 엔진 재생성 | `make models` |

일반 실행은 `models/trt/`에 준비된 엔진을 사용한다. `make run`과 `make eval`은 소스가 바뀌면 먼저 다시 빌드한다. 새 엔진을 별도 경로에서 시험하려면 다음처럼 실행한다.

```sh
make models MODEL_OUT="runs/new-models/trt"
make run SET=t01 MODEL_ROOT="runs/new-models" OUT="runs/new-models/t01.png"
```

<details>
<summary>빌드 환경, 소스 구조, 장애 복구 및 개발용 검증</summary>

빌드에는 Jetson의 OpenCV 4.8, CUDA 13.2, cuBLAS, TensorRT 10.16.2, GNU Make와 C++17 컴파일러를 사용한다. `ONDEVICE_ENV`의 기본값은 `~/miniforge3/envs/ondevice`이며 공식 Python 채점과 모델 변환에 사용한다. `TRT_PYTHON`은 JetPack TensorRT 바인딩을 제공하는 `/usr/bin/python3`이다. 일반 추론은 C++/CUDA와 TensorRT로 수행한다.

| 프로젝트 경로 | 내용 |
| --- | --- |
| `data/Jetson ERP/` | 교수님 원본 `run_eval.py`, `score.py`, `common.py` 및 공개 훈련 세트 10개 |
| `models/trt/` | `superpoint.engine`, LightGlue 층별 엔진 9개, `lightglue_heads.bin` |
| `models/torch_home/hub/checkpoints/` | 공식 LPIPS 채점용 AlexNet과 변환용 SuperPoint·LightGlue 원본 가중치 |
| `third_party/LightGlue/` | 오프라인 변환·대조용 LightGlue 소스, 원본 README와 라이선스 |

Make 변수 `CUDA_HOME`, `CUDA_ARCH`, `OPENCV_INCLUDE`로 빌드 환경을 변경할 수 있다. 변환에 사용한 패키지의 원본과 라이선스는 [LightGlue README](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/README.md)와 [LICENSE](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE)에 있다.

## 소스 구조

세 기능의 공용 헤더는 `include/erp/`에 있다. 실행 흐름은 `src/app/worker.cpp`에서 볼 수 있다. 각 기능의 내부 헤더와 CUDA 커널은 해당 구현과 같은 폴더에 둔다.

| 파일 | 역할 |
| --- | --- |
| `src/app/run_s2.cpp` | 초기 PNG 저장, 별도 작업 프로세스 실행, 시간 제한과 대체 경로 처리 |
| `src/app/worker.cpp` | 이미지 읽기, 매칭·기하·배치·렌더링 연결, 진단 JSON 작성 |
| `src/matching/matching.cpp`, `src/matching/sift_cuda.cu` | RootSIFT, SuperPoint, 가변 특징점 수와 조기 종료를 지원하는 LightGlue, CUDA 스트림 3개를 사용하는 쌍 매칭 |
| `src/matching/superpoint.cu`, `src/matching/lightglue.cu` | 특징점 검출·샘플링과 LightGlue 매칭 제어 |
| `src/matching/trt_runtime.cpp` | TensorRT 엔진 로딩과 CUDA 스트림별 추론 실행 |
| `src/geometry/geometry.cpp`, `src/geometry/geometry_cuda.cu` | 화각 후보 선택, 회전 RANSAC, 촬영 패턴 기반 간선 검사, 슬롯 배정, 번들 조정, 수평 정렬 |
| `src/render/place.cpp` | 저해상도 합성 영상과 미등록 사진의 국소 밝기 패턴 비교, 빈 슬롯 배정 |
| `src/render/render.cpp`, `src/render/render_cuda.cu` | 사진별 밝기 보정, 픽셀 투영·양선형 보간·가중 블렌딩의 CPU 및 CUDA 경로 |

밝기 보정은 GPU에서 겹침 통계를 집계한다. 기하 계산은 기본적으로 CPU를 사용한다. `ERP_RANSAC=cuda`로 실행하면 CUDA에서 회전 후보의 인라이어 수를 계산한다. 이 옵션의 비교 측정은 검증 결과에 포함했다.

## 장애 시 동작

실행기는 출력 경로에 회색 PNG를 먼저 저장한다. 작업 프로세스는 별도 임시 폴더에 결과를 작성한다. 정상 종료와 PNG 재디코딩을 확인한 뒤 최종 출력 파일을 원자적으로 교체한다. 작업이 멈추면 부모 프로세스가 해당 작업을 종료한다.

기본 하이브리드의 누적 제한은 190초, GPU SIFT는 255초, CPU SIFT는 235초, 공칭 포즈 렌더는 285초다. CUDA 초기화 실패 시 한 번 재시도한 뒤 CPU SIFT와 CPU 공칭 렌더를 시도한다. 엔진을 읽을 수 없으면 GPU SIFT를 시도한다. 모든 단계가 실패하면 초기 회색 PNG가 남고 진단 JSON의 `matcher`는 `gray`가 된다. 품질 평가에서는 공칭·회색 출력과 정상 하이브리드 출력을 구분한다.

## 개발용 검증

`tools/validate.py`는 단계별 처리 시간과 매칭 통계를 수집한다. `score_fast.py`는 개발 중 빠른 재채점에 사용할 수 있다. 공식 성적은 `make eval`이 생성한 `summary.json`에서 확인한다.

```sh
python3 tools/validate.py --sets "data/Jetson ERP/sets" --out runs/dev-train10
```

</details>
