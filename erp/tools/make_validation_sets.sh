#!/usr/bin/env bash
# 외부(CC0) 파노라마에서 검증 세트 생성: 파노라마마다 시드 하나. 제공 make_set.py 를 기본 파라미터로 그대로 사용한다.
# 사용: tools/make_validation_sets.sh [시드 시작값=8001]   (훈련 시드 1001~1010 과 겹치지 않게 8000번대 사용)
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-8001}
mkdir -p data_ext/sets
for pano in data_ext/panos/*.jpg; do
  name=$(basename "$pano" .jpg)
  out="data_ext/sets/${name}"
  if [[ -d "$out/hidden" && -d "$out/public/images" ]]; then SEED=$((SEED+1)); continue; fi
  .venv/bin/python "data/Jetson ERP/make_set.py" --erp "$pano" --out "$out" --seed "$SEED" > /dev/null
  echo "생성 $name seed=$SEED"
  SEED=$((SEED+1))
done
