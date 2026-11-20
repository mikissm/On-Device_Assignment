"""제출용 진입점: 사진 폴더 → ERP PNG. hidden/ 은 읽지 않는다.
사용: python run_s2.py --images <dir> --out <png> [--debug <json>]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / "models" / "torch_home"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erp_pano.pipeline import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--debug", default=None)
ap.add_argument("--matcher", choices=["sift", "lightglue", "hybrid"], default="sift")
ap.add_argument("--no_place", action="store_true", help="미등록 사진 광도 배치 끄기(S2 기준선)")
a = ap.parse_args()
info = run(a.images, a.out, place=not a.no_place, matcher=a.matcher)
print(json.dumps({k: info[k] for k in ("registered", "hfov_est", "total_sec", "timing")}, ensure_ascii=False))
if a.debug:
    Path(a.debug).write_text(json.dumps(info, indent=1, ensure_ascii=False))
