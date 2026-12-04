# Jetson ERP 실행 방법

## SSH 접속 후 환경 설정과 빌드

```sh
cd ~/On-Device_Assignment
mamba activate erp
make -j2 build
```

## 전체 10세트 평가

```sh
make eval       # t01~t10 실행 및 채점
make summary    # 최근 평가의 세트별 점수와 평균 확인
```

## 한 세트만 실행

`t03`을 원하는 세트 번호(`t01`~`t10`)로 바꾼다.

| 할 일 | 명령 |
| --- | --- |
| 한 세트 실행 및 공식 채점 | `make eval-one SET=t03` |
| PNG 생성 (`runs/example/t03.png`) | `make run SET=t03` |
| 생성한 PNG 채점 | `make score SET=t03` |

## 경로를 직접 지정할 때

`IMAGES`에 입력 사진 폴더를, `OUT`에 저장할 PNG 경로를 넣는다. 상대 경로는 프로젝트 폴더 기준이다.

```sh
make run IMAGES="data/Jetson ERP/sets/t03/public/images" OUT="runs/custom/t03.png"
```

이 PNG를 채점할 때는 입력 사진에 해당하는 `SET`과 같은 `OUT`을 사용한다. `SCORE_JSON`은 점수를 저장할 경로다.

```sh
make score SET=t03 OUT="runs/custom/t03.png" SCORE_JSON="runs/custom/t03.score.json"
```
