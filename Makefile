CXX ?= g++
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= sm_87
ONDEVICE_ENV ?= $(HOME)/miniforge3/envs/ondevice
OPENCV_INCLUDE ?= /usr/include/opencv4
BUILD := build
PYTHON ?= $(ONDEVICE_ENV)/bin/python
TRT_PYTHON ?= /usr/bin/python3
SETS ?= data/Jetson ERP/sets
SET ?= t01
IMAGES ?= $(SETS)/$(SET)/public/images
OUT ?= runs/example/$(SET).png
DEBUG ?=
SCORE_JSON ?= runs/example/$(SET).score.json
MODEL_ROOT ?= models
MODEL_OUT ?= $(MODEL_ROOT)/trt
EVAL_ROOT ?= runs/official
RUNNER = $(if $(filter /%,$(BUILD)),$(BUILD),./$(BUILD))/run_s2
CXXFLAGS ?= -O3 -DNDEBUG
CPPFLAGS += -Iinclude -I$(OPENCV_INCLUDE) -I$(CUDA_HOME)/include
OPENCV_LIBS := -lopencv_calib3d -lopencv_features2d -lopencv_imgproc -lopencv_imgcodecs -lopencv_core
CUDA_LIBS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart
RUNNER_OBJECT := $(BUILD)/app/run_s2.o
WORKER_OBJECTS := $(addprefix $(BUILD)/, \
	app/worker.o \
	geometry/geometry.o geometry/photometric.o geometry/geometry_cuda.o \
	matching/matching.o matching/trt_runtime.o matching/sift_cuda.o matching/superpoint.o matching/lightglue.o \
	render/render.o render/radiometry.o render/render_cuda.o render/place.o)

.DEFAULT_GOAL := build
.PHONY: all build run score eval eval-one summary help models trt-models
all: build
build: $(BUILD)/run_s2 $(BUILD)/erp_worker

run: build
	@test -d "$(IMAGES)" || { echo "입력 사진 폴더를 찾을 수 없습니다: $(IMAGES)" >&2; exit 1; }
	@test -d "$(MODEL_ROOT)" || { echo "모델 폴더를 찾을 수 없습니다: $(MODEL_ROOT)" >&2; exit 1; }
	@flock -s "$(MODEL_ROOT)" env ERP_MODEL_DIR="$(MODEL_ROOT)" "$(RUNNER)" \
		--images "$(IMAGES)" --out "$(OUT)" $(if $(DEBUG),--debug "$(DEBUG)")
	@printf 'PNG: %s\n' "$(OUT)"

score:
	@mkdir -p -- "$$(dirname -- "$(SCORE_JSON)")"
	@PYTHONDONTWRITEBYTECODE=1 TORCH_HOME="$(CURDIR)/models/torch_home" "$(PYTHON)" \
		"data/Jetson ERP/score.py" --set "$(SETS)/$(SET)" --pred "$(OUT)" --json "$(SCORE_JSON)"

eval eval-one: build
	@bash tools/run_official_eval.sh "$(PYTHON)" "$(SETS)" "$(RUNNER)" "$(MODEL_ROOT)" "$(EVAL_ROOT)" $(if $(filter eval-one,$@),"$(SET)")

summary:
	@"$(PYTHON)" tools/official_summary.py --runs-dir "$(EVAL_ROOT)" $(if $(RESULT),"$(RESULT)")

help:
	@printf '%s\n' \
	  'make -j2 build                         C++ 실행기와 워커 빌드' \
	  'make run [SET=t01]                     한 세트 추론, 기본 runs/example/<SET>.png' \
	  'make run IMAGES="..." OUT="..."        지정한 입력 폴더와 PNG 경로 사용' \
	  'make score SET=t01 OUT="..."           저장된 PNG를 교수님 score.py로 채점' \
	  'make eval                              공식 전체 평가, 매번 새 결과 폴더 생성' \
	  'make eval-one SET=t03                  공식 한 세트 평가' \
	  'make summary [RESULT="..."]            공식 summary.json 표로 보기' \
	  'make models [MODEL_OUT="..."]          로컬 체크포인트로 TensorRT 엔진 재생성'

$(BUILD)/geometry/geometry.o: CPPFLAGS += -DERP_GEOMETRY_CUDA

$(BUILD)/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -MMD -MP -c $< -o $@

$(BUILD)/%.o: src/%.cu
	@mkdir -p $(@D)
	$(CUDA_HOME)/bin/nvcc $(CPPFLAGS) -arch=$(CUDA_ARCH) -O3 -std=c++17 -MMD -MP -c $< -o $@

$(BUILD)/run_s2: $(RUNNER_OBJECT)
	$(CXX) $^ -o $@ -lopencv_imgcodecs -lopencv_core

$(BUILD)/erp_worker: $(WORKER_OBJECTS)
	$(CXX) $^ -o $@ $(OPENCV_LIBS) $(CUDA_LIBS) -lnvinfer -lcublas -pthread

models: trt-models

trt-models:
	@bash tools/build_models.sh "$(PYTHON)" "$(TRT_PYTHON)" "$(MODEL_OUT)"

-include $(RUNNER_OBJECT:.o=.d) $(WORKER_OBJECTS:.o=.d)
