# Jetson ERP 실행 방법

## SSH 접속 후 환경 설정과 빌드

```sh
cd ~/On-Device_Assignment
mamba activate erp
make -j2 build
```

## 전체 10세트 평가

```sh
make eval
```

`make eval`을 실행하면 `runs/official/` 아래에 이번 평가의 결과 폴더가 생긴다. 아래 출력 예시에서 `공식 평가 결과:` 뒤의 경로가 그 폴더다.

```text
공식 평가 결과: /home/robit-on/On-Device_Assignment/On-Device_Assignment/runs/official/20261204-171746-rfPRVext
t01  ok              7.6 s  quality 98.9
t02  ok              6.9 s  quality 99.3
...
t10  ok              7.9 s  quality 99.1
mean time 7.02 s, mean quality 99.13
```

평가가 끝나면 같은 폴더에 저장된 `summary.json`의 경로와 요약 표가 출력된다.

### 저장된 평가 결과 다시 보기

```sh
make summary
```

`make summary`를 실행하면 아래와 같이 첫 줄에 저장된 `summary.json`의 경로(프로젝트 폴더 기준)가 나오고, 이어서 평가 결과가 표시된다.

```text
runs/official/20261204-171746-rfPRVext/summary.json
set  status          score   seconds
t01  ok              98.89      7.57
t02  ok              99.32      6.90
t03  ok              99.10      6.12
t04  ok              99.23      6.26
t05  ok              99.33      6.61
t06  ok              99.00      7.52
t07  ok              98.98      7.97
t08  ok              99.19      7.07
t09  ok              99.16      6.36
t10  ok              99.07      7.86
10세트  평균 품질 99.13점  평균 시간 7.02초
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
