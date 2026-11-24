#!/usr/bin/env bash
# Jetson(aarch64, JetPack) 용 환경 보완 스크립트. !! 노트북에서 작성했고 Jetson 에서는 아직 실행해 보지 않았다 !!
#
# setup.sh(노트북용)와 다른 점:
#   - 새 가상환경을 만들지 않는다. 이미 CUDA 용 torch/torchvision 이 들어 있는 "현재 활성 환경"에 설치한다.
#   - torch / torchvision / numpy / opencv 는 설치·교체하지 않는다(JetPack 빌드를 보호). 이미 있는 버전을 constraint 로 고정한다.
#   - 부족한 것만 설치: scipy, scikit-image, lpips, kornia, LightGlue(고정 커밋), 가중치(SHA256 검증)
#
# 사용 (먼저 torch 가 들어 있는 환경을 활성화한다. 예: conda activate ondevice):
#   ./setup_jetson.sh [--data-zip <제공 데이터 ZIP>] [--smoke] [--dry-run]
#   PYTHON=/path/to/python ./setup_jetson.sh      # 활성 환경 대신 지정한 파이썬 사용
#
# 제공 데이터는 챌린지 외 사용·외부 공개 금지다. 노트북에서 옮길 때는 내부 전송(scp 등)만 쓴다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ERP="$ROOT/erp"
PY="${PYTHON:-python}"
LIGHTGLUE_URL="https://github.com/cvg/LightGlue.git"
LIGHTGLUE_COMMIT="5a650c444718caffc2669dc0094cde908f42dd73"
CKPT="$ERP/models/torch_home/hub/checkpoints"
SUMS="$ERP/models/SHA256SUMS"
DATA_ZIP=""; RUN_SMOKE=0; DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-zip) DATA_ZIP="${2:?--data-zip 뒤에 ZIP 경로가 필요합니다}"; shift 2 ;;
    --smoke) RUN_SMOKE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "알 수 없는 옵션: $1"; exit 1 ;;
  esac
done
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() { if [[ $DRY -eq 1 ]]; then echo "[dry-run] $*"; else "$@"; fi; }

# ---------------------------------------------------------------- 0) 환경 점검
say "0/6 현재 환경 점검"
command -v "$PY" >/dev/null || { echo "파이썬을 찾을 수 없습니다. torch 가 있는 환경을 활성화하거나 PYTHON=... 로 지정하세요."; exit 1; }
"$PY" - <<'PYEOF' || { echo "torch(CUDA) 가 이 환경에 없습니다. JetPack 용 torch 가 설치된 환경에서 실행하세요."; exit 1; }
import platform, sys, torch
print("python", sys.version.split()[0], "|", platform.machine(), "| torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("경고: CUDA 를 쓸 수 없습니다. (CPU 로는 시간 측정이 의미 없음)")
PYEOF
for m in torchvision numpy cv2; do
  "$PY" -c "import $m; print('$m', $m.__version__)" 2>/dev/null || echo "경고: $m 이 없습니다."
done
# opencv-python 과 -headless 가 함께 있으면 충돌하므로 알려만 준다(자동 삭제하지 않음)
if "$PY" -m pip list 2>/dev/null | grep -qi '^opencv-python '; then
  if "$PY" -m pip list 2>/dev/null | grep -qi '^opencv-python-headless '; then
    echo "주의: opencv-python 과 opencv-python-headless 가 둘 다 설치돼 있습니다. 하나만 남기는 것을 권장합니다(자동 삭제하지 않음)."
  fi
fi

# ---------------------------------------------------------------- 1) 보호용 constraint
say "1/6 기존 torch/torchvision/numpy/opencv 버전 고정"
CONS="$(mktemp)"
"$PY" -m pip list --format=freeze 2>/dev/null | grep -i -E '^(torch|torchvision|torchaudio|numpy|opencv[-a-z]*)==' > "$CONS" || true
cat "$CONS"

# ---------------------------------------------------------------- 2) 부족한 패키지
say "2/6 scipy, scikit-image, lpips, kornia (기존 패키지는 교체하지 않음)"
run "$PY" -m pip install -q -c "$CONS" scipy scikit-image "lpips==0.1.4" "kornia==0.9.2"

# ---------------------------------------------------------------- 3) LightGlue
say "3/6 LightGlue ($LIGHTGLUE_COMMIT)"
LG="$ERP/third_party/LightGlue"
if [[ $DRY -eq 0 ]]; then
  if [[ ! -d "$LG/.git" ]]; then mkdir -p "$ERP/third_party"; git clone -q "$LIGHTGLUE_URL" "$LG"; fi
  if [[ "$(git -C "$LG" rev-parse HEAD)" != "$LIGHTGLUE_COMMIT" ]]; then
    git -C "$LG" fetch -q origin "$LIGHTGLUE_COMMIT" 2>/dev/null || git -C "$LG" fetch -q origin
    git -C "$LG" checkout -q "$LIGHTGLUE_COMMIT"
  fi
  "$PY" -m pip install -q -e "$LG" --no-deps
else echo "[dry-run] LightGlue clone/checkout/pip install -e"; fi

# ---------------------------------------------------------------- 4) 가중치
say "4/6 사전학습 가중치 + SHA256 검증"
mkdir -p "$CKPT"
fetch() {
  local name="$1" url="$2" want have
  want="$(awk -v n="$name" '$2==n {print $1}' "$SUMS")"
  [[ -n "$want" ]] || { echo "SHA256SUMS 에 $name 항목이 없습니다."; exit 1; }
  if [[ -f "$CKPT/$name" ]] && have="$(sha256sum "$CKPT/$name" | awk '{print $1}')" && [[ "$have" == "$want" ]]; then
    echo "OK(이미 있음) $name"; return
  fi
  if [[ $DRY -eq 1 ]]; then echo "[dry-run] 다운로드 $name"; return; fi
  echo "다운로드 $name"
  curl -fL --retry 3 -o "$CKPT/$name.part" "$url"
  have="$(sha256sum "$CKPT/$name.part" | awk '{print $1}')"
  if [[ "$have" != "$want" ]]; then rm -f "$CKPT/$name.part"; echo "SHA256 불일치: $name"; exit 1; fi
  mv "$CKPT/$name.part" "$CKPT/$name"; echo "OK $name"
}
fetch superpoint_v1.pth                     "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth"
fetch superpoint_lightglue_v0-1_arxiv.pth   "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth"
fetch alexnet-owt-7be5be79.pth              "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
echo "(SuperPoint 가중치는 제한(비상업) 라이선스입니다.)"

# ---------------------------------------------------------------- 5) 데이터
say "5/6 제공 데이터"
if [[ -d "$ERP/data/Jetson ERP/sets" ]]; then echo "이미 있음 - 건너뜀"
elif [[ -n "$DATA_ZIP" ]]; then
  [[ -f "$DATA_ZIP" ]] || { echo "ZIP 을 찾을 수 없습니다: $DATA_ZIP"; exit 1; }
  if [[ $DRY -eq 1 ]]; then echo "[dry-run] unzip $DATA_ZIP"; else mkdir -p "$ERP/data"; unzip -q -o "$DATA_ZIP" -d "$ERP/data"; echo "해제 완료 -> $ERP/data"; fi
else echo "없음. 필요하면: ./setup_jetson.sh --data-zip <ZIP 경로> (내부 전송으로만 옮길 것)"; fi

# ---------------------------------------------------------------- 6) 점검
say "6/6 import 점검"; [[ $RUN_SMOKE -eq 1 ]] && echo "(스모크 포함)"
if [[ $DRY -eq 0 ]]; then
  "$PY" - <<'PYEOF'
import importlib
for m in ["torch", "torchvision", "numpy", "cv2", "scipy", "skimage", "lpips", "kornia", "lightglue"]:
    try:
        mod = importlib.import_module(m); print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, e)
PYEOF
  if [[ $RUN_SMOKE -eq 1 ]]; then
    if [[ ! -d "$ERP/data/Jetson ERP/sets" ]]; then echo "데이터가 없어 스모크 테스트를 건너뜁니다 (--data-zip 필요)."
    else
      # unshare(네트워크 네임스페이스 분리)가 막힌 Jetson 커널에서는 --offline 이 시작도 못 한다 → 일반 실행으로 대체
      if unshare -rn true 2>/dev/null; then
        (cd "$ERP" && PYTHON="$PY" ./run_smoke.sh --offline) || echo "스모크 실패: 위 로그를 확인하세요."
      else
        echo "unshare 를 쓸 수 없어 오프라인 분리 없이 스모크를 실행합니다(가중치는 models/torch_home 에서만 읽음)."
        (cd "$ERP" && PYTHON="$PY" ./run_smoke.sh) || echo "스모크 실패: 위 로그를 확인하세요."
      fi
    fi
  fi
fi
say "완료"
echo "다음: cd erp && $PY run_s2.py --images <사진 폴더> --out out.png --matcher hybrid"
