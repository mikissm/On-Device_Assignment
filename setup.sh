#!/usr/bin/env bash
# Jetson ERP 로컬 개발 환경 자동 구성 (노트북/CUDA GPU). 여러 번 실행해도 안전하다(이미 된 단계는 건너뜀).
#
# 하는 일
#   1) erp/.venv 가상환경 생성 (시스템 Python 은 변경하지 않음)
#   2) PyTorch(CUDA 빌드) + requirements.txt 설치
#   3) 공식 LightGlue 를 지정 commit 으로 받아 설치 (erp/third_party/LightGlue)
#   4) 사전학습 가중치 3개 다운로드 후 SHA256 검증 (erp/models/torch_home/hub/checkpoints)
#   5) (선택) 제공 데이터 ZIP 해제 (erp/data)
#   6) (선택) 오프라인 스모크 테스트
#
# 사용법
#   ./setup.sh                              # 기본: CUDA 12.8 빌드
#   ./setup.sh --data-zip ~/Downloads/"Jetson ERP-....zip" --smoke
#   TORCH_CUDA=cu126 ./setup.sh             # 다른 CUDA 빌드 (cu126, cu128, cu130 등 PyTorch 가 제공하는 태그)
#   ./setup.sh --cpu                        # GPU 없이 CPU 빌드 (속도 측정에는 쓸 수 없음)
#
# 주의: Jetson(aarch64) 설치는 이 스크립트의 범위가 아니다. JetPack 호환은 별도로 확인해야 한다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ERP="$ROOT/erp"
VENV="$ERP/.venv"
PY="$VENV/bin/python"
TORCH_VERSION="2.11.0"
TORCHVISION_VERSION="0.26.0"
TORCH_CUDA="${TORCH_CUDA:-cu128}"
LIGHTGLUE_URL="https://github.com/cvg/LightGlue.git"
LIGHTGLUE_COMMIT="5a650c444718caffc2669dc0094cde908f42dd73"
CKPT="$ERP/models/torch_home/hub/checkpoints"
SUMS="$ERP/models/SHA256SUMS"

DATA_ZIP=""; RUN_SMOKE=0; CPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-zip) DATA_ZIP="${2:?--data-zip 뒤에 ZIP 경로가 필요합니다}"; shift 2 ;;
    --smoke) RUN_SMOKE=1; shift ;;
    --cpu) CPU=1; shift ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "알 수 없는 옵션: $1 (./setup.sh --help)"; exit 2 ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "필요한 명령이 없습니다: $1"; exit 1; }; }

need python3; need git; need curl; need sha256sum
python3 - <<'PYEOF' || { echo "Python 3.10 이상이 필요합니다."; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)
PYEOF
python3 -c "import venv" 2>/dev/null || { echo "python3-venv 가 필요합니다 (예: sudo apt install python3-venv)"; exit 1; }

# ---------------------------------------------------------------- 1) 가상환경
say "1/6 가상환경 ($VENV)"
if [[ -x "$PY" ]]; then echo "이미 있음 - 건너뜀"; else python3 -m venv "$VENV"; fi
"$PY" -m pip install -q --upgrade pip

# ---------------------------------------------------------------- 2) PyTorch + 의존성
say "2/6 PyTorch + requirements.txt"
if "$PY" -c "import torch, torchvision" 2>/dev/null; then
  echo "torch $("$PY" -c 'import torch; print(torch.__version__)') 설치돼 있음 - 건너뜀"
else
  if [[ $CPU -eq 1 ]]; then IDX="https://download.pytorch.org/whl/cpu"; else IDX="https://download.pytorch.org/whl/$TORCH_CUDA"; fi
  "$PY" -m pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$IDX"
fi
"$PY" -m pip install -q -r "$ROOT/requirements.txt"

# ---------------------------------------------------------------- 3) LightGlue
say "3/6 LightGlue ($LIGHTGLUE_COMMIT)"
LG="$ERP/third_party/LightGlue"
if [[ ! -d "$LG/.git" ]]; then
  mkdir -p "$ERP/third_party"
  git clone -q "$LIGHTGLUE_URL" "$LG"
fi
if [[ "$(git -C "$LG" rev-parse HEAD)" != "$LIGHTGLUE_COMMIT" ]]; then
  git -C "$LG" fetch -q origin "$LIGHTGLUE_COMMIT" 2>/dev/null || git -C "$LG" fetch -q origin
  git -C "$LG" checkout -q "$LIGHTGLUE_COMMIT"
fi
"$PY" -m pip install -q -e "$LG" --no-deps   # 의존성은 requirements.txt 와 torch 로 이미 충족

# ---------------------------------------------------------------- 4) 가중치
say "4/6 사전학습 가중치 + SHA256 검증"
mkdir -p "$CKPT"
fetch() {  # fetch <파일명> <URL>
  local name="$1" url="$2" want have
  want="$(awk -v n="$name" '$2==n {print $1}' "$SUMS")"
  [[ -n "$want" ]] || { echo "SHA256SUMS 에 $name 항목이 없습니다."; exit 1; }
  if [[ -f "$CKPT/$name" ]] && have="$(sha256sum "$CKPT/$name" | awk '{print $1}')" && [[ "$have" == "$want" ]]; then
    echo "OK(이미 있음) $name"; return
  fi
  echo "다운로드 $name"
  curl -fL --retry 3 -o "$CKPT/$name.part" "$url"
  have="$(sha256sum "$CKPT/$name.part" | awk '{print $1}')"
  if [[ "$have" != "$want" ]]; then
    rm -f "$CKPT/$name.part"
    echo "SHA256 불일치: $name (기대 $want, 실제 $have)"; exit 1
  fi
  mv "$CKPT/$name.part" "$CKPT/$name"; echo "OK $name"
}
fetch superpoint_v1.pth                     "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth"
fetch superpoint_lightglue_v0-1_arxiv.pth   "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth"
fetch alexnet-owt-7be5be79.pth              "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
echo "(SuperPoint 가중치는 제한(비상업) 라이선스입니다. 자세한 내용은 erp/README.md)"

# ---------------------------------------------------------------- 5) 데이터
say "5/6 제공 데이터"
if [[ -d "$ERP/data/Jetson ERP/sets" ]]; then
  echo "이미 있음 - 건너뜀"
elif [[ -n "$DATA_ZIP" ]]; then
  need unzip
  [[ -f "$DATA_ZIP" ]] || { echo "ZIP 을 찾을 수 없습니다: $DATA_ZIP"; exit 1; }
  mkdir -p "$ERP/data"; unzip -q -o "$DATA_ZIP" -d "$ERP/data"; echo "해제 완료 -> $ERP/data"
else
  echo "제공 데이터는 저장소에 없습니다(외부 공개 금지). 받은 ZIP 이 있으면:"
  echo "  ./setup.sh --data-zip <ZIP 경로>"
fi

# ---------------------------------------------------------------- 6) 스모크 테스트
say "6/6 스모크 테스트"
if [[ $RUN_SMOKE -eq 1 ]]; then
  if [[ ! -d "$ERP/data/Jetson ERP/sets" ]]; then echo "데이터가 없어 스모크 테스트를 건너뜁니다 (--data-zip 필요)."; else
    "$ERP/run_smoke.sh" --offline
  fi
else
  echo "건너뜀 (실행하려면 --smoke). 직접 실행: erp/run_smoke.sh --offline"
fi

say "완료"
"$PY" - <<'PYEOF'
import torch, cv2
print("python", __import__("sys").version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| available", torch.cuda.is_available(), "| opencv", cv2.__version__)
PYEOF
echo "다음: cd erp && .venv/bin/python run_s2.py --images <사진 폴더> --out out.png --matcher sift"
