#!/usr/bin/env bash
# The original evaluator kills new same-UID processes after each set.
# A private PID namespace confines that cleanup to this evaluation.
set -euo pipefail

python=$1
sets=$(realpath -- "$2")
runner=$3
model_root=$(realpath -- "$4")
run_root=$5
shift 5
official='data/Jetson ERP'
torch_home="$PWD/models/torch_home"
checkpoint="$torch_home/hub/checkpoints/alexnet-owt-7be5be79.pth"
[[ -r "$checkpoint" ]] || { echo "공식 채점용 가중치 누락: $checkpoint" >&2; exit 1; }
if [[ $# -gt 0 && ! -d "$sets/$1/public/images" ]]; then
    echo "평가할 세트를 찾을 수 없습니다: $1" >&2
    exit 1
fi

only=()
if [[ $# -gt 0 ]]; then only=(--only "$1"); fi
mkdir -p -- "$run_root"
result=$(mktemp -d -- "$(realpath -- "$run_root")/$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
printf '공식 평가 결과: %s\n' "$result"
# Quote the executable for the shell template consumed by run_eval.py.
printf -v template '%q --images "{images}" --out "{out}"' "$runner"
flock -s "$model_root" \
    sudo -n unshare --mount --propagation private --pid --fork --kill-child --mount-proc \
    setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups --reset-env --no-new-privs \
    env PYTHONDONTWRITEBYTECODE=1 TORCH_HOME="$torch_home" ERP_MODEL_DIR="$model_root" \
    "$python" -u "$official/run_eval.py" --sets "$sets" --cmd "$template" \
    --out "$result" --limit 300 --score "${only[@]}"
"$python" tools/official_summary.py "$result" --sets-dir "$sets" "${only[@]}"
