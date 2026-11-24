#!/usr/bin/env bash
# 스모크 테스트 실행. 가중치는 models/torch_home 에서만 읽는다.
# 사용: ./run_smoke.sh            (일반 실행)
#       ./run_smoke.sh --offline  (네트워크 네임스페이스를 분리해 인터넷 없이 실행)
set -euo pipefail
cd "$(dirname "$0")"
export TORCH_HOME="$PWD/models/torch_home"
export PYTHONNOUSERSITE=1
PY="${PYTHON:-.venv/bin/python}"   # Jetson 등에서는 PYTHON=... 로 지정
if [[ "${1:-}" == "--offline" ]]; then
  exec unshare -rn "$PY" smoke_test.py
fi
exec "$PY" smoke_test.py
