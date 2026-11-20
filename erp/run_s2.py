"""제출용 진입점: 사진 폴더 → ERP PNG. hidden/ 은 읽지 않는다.
사용: python run_s2.py --images <dir> --out <png> [--matcher hybrid|sift|lightglue] [--debug <json>]

안전장치: 어떤 예외가 나도 유효한 2048x1024 PNG 를 남기도록 단계별로 강등한다.
  1) 시작 직후 회색 PNG 를 먼저 써 둔다(이후 단계가 모두 실패해도 파일은 남는다)
  2) 지정한 매처(기본 hybrid) → 실패하면 SIFT → 실패하면 회색 PNG 유지
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / "models" / "torch_home"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from erp_pano.pipeline import run, save_png_atomic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--debug", default=None)
ap.add_argument("--matcher", choices=["sift", "lightglue", "hybrid"], default="hybrid")
ap.add_argument("--no_place", action="store_true", help="미등록 사진 광도 배치 끄기(S2 기준선)")
a = ap.parse_args()

out = Path(a.out)
try:
    save_png_atomic(out, np.full((1024, 2048, 3), 128, np.uint8))  # 0) 플레이스홀더
except Exception:
    traceback.print_exc()

info, used = None, None
attempts = [a.matcher] + ([m for m in ("sift",) if m != a.matcher])
for m in attempts:
    try:
        info = run(a.images, out, place=not a.no_place, matcher=m)
        used = m
        break
    except Exception:
        print(f"[run_s2] 매처 {m} 실패 -> 다음 단계로 강등", file=sys.stderr)
        traceback.print_exc()
if info is None:
    print("[run_s2] 모든 단계 실패: 회색 플레이스홀더 PNG 를 유지합니다", file=sys.stderr)
    sys.exit(0)

print(json.dumps({"matcher": used, **{k: info[k] for k in ("registered", "hfov_est", "total_sec", "timing")}}, ensure_ascii=False))
if a.debug:
    try:
        Path(a.debug).write_text(json.dumps(info, indent=1, ensure_ascii=False))
    except Exception:
        traceback.print_exc()
