"""S1 진단 합성기: 정답 포즈(상한)와 공칭 슬롯(하한) 합성 후 공식 score.py 로 채점.

!! 이 스크립트는 hidden/true_poses.json 을 읽는다 (진단 전용). 제출 추론 경로에서는 절대 사용하지 않는다.
변형(variant):
  gt_oracle      정답 포즈·정답 화각·정답 이득
  gt_est         정답 포즈·정답 화각·이득은 겹침에서 추정
  gt_nogain      정답 포즈·정답 화각·이득 보정 없음
  nom_est        공칭 슬롯 포즈(슬롯 배정은 정답 순서 사용)·정답 화각·추정 이득
  nom_est_mid    공칭 슬롯 포즈·화각 74.5° 고정·추정 이득
사용: .venv/bin/python run_baselines.py --variants gt_oracle gt_est --sets t01 t02
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from erp_pano.geom import capture_plan, pose_to_R, load_json, DATA  # noqa: E402
from erp_pano.render import render_erp, estimate_gains  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True)
ap.add_argument("--sets", nargs="*", default=None)
ap.add_argument("--out", default=str(ROOT / "runs"))
ap.add_argument("--no_score", action="store_true")
a = ap.parse_args()

sets_dir = DATA / "sets"
ids = a.sets or sorted(p.name for p in sets_dir.iterdir() if (p / "public" / "images").is_dir())
plan = capture_plan()
rows = []
for var in a.variants:
    out_dir = Path(a.out) / var
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        sdir = sets_dir / sid
        tp = load_json(sdir / "hidden" / "true_poses.json")  # 진단 전용
        shots = tp["shots"]
        images = [cv2.imread(str(sdir / "public" / "images" / s["image"]), cv2.IMREAD_COLOR) for s in shots]
        t0 = time.perf_counter()
        hfov = tp["hfov_deg"]
        if var.startswith("gt"):
            Rs = [pose_to_R(s["yaw_deg"], s["pitch_deg"], s["roll_deg"]) for s in shots]
        else:
            Rs = [pose_to_R(yw, pt, 0.0) for (yw, pt) in plan]
            if var == "nom_est_mid":
                hfov = 74.5
        if var == "gt_oracle":
            gains = np.array([np.array(s["wb"]) * s["gain"] for s in shots])[:, ::-1]  # RGB→BGR
        elif var == "gt_nogain":
            gains = None
        else:
            gains = estimate_gains(images, Rs, hfov)
        erp = render_erp(images, Rs, hfov, gains=gains)
        sec = time.perf_counter() - t0
        png = out_dir / f"{sid}.png"
        cv2.imwrite(str(png), erp)
        row = {"variant": var, "set": sid, "render_sec": round(sec, 2), "hfov_used": round(hfov, 2)}
        if not a.no_score:
            js = out_dir / f"{sid}.json"
            subprocess.run([sys.executable, str(DATA / "score.py"), "--set", str(sdir), "--pred", str(png),
                            "--json", str(js)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if js.exists():
                r = json.loads(js.read_text())
                row.update({k: r.get(k) for k in ("psnr", "lpips", "tilt_deg", "score", "seam_ratio")})
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    sub = [r for r in rows if r["variant"] == var and r.get("score") is not None]
    if sub:
        print(f"== {var}: mean score {np.mean([r['score'] for r in sub]):.2f}  psnr {np.mean([r['psnr'] for r in sub]):.2f}"
              f"  lpips {np.mean([r['lpips'] for r in sub]):.4f}  n={len(sub)}", flush=True)
(Path(a.out) / "baselines_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
