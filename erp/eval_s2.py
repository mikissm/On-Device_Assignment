"""run_s2.py 를 세트마다 실행(시간 측정)하고 공식 score.py 로 채점한다.
진단용으로만 hidden/ 을 읽는다(화각 오차, 슬롯 배정 정확도). 제출 경로(run_s2.py)는 hidden/ 을 읽지 않는다.
run_eval.py 는 같은 계정의 새 프로세스를 kill 하므로 쓰지 않는다.
사용: .venv/bin/python eval_s2.py --out runs/s2 [--sets t01 t02]
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Jetson ERP"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "runs" / "s2"))
ap.add_argument("--sets", nargs="*", default=None)
ap.add_argument("--sets_dir", default=None, help="세트 폴더(기본: 제공 훈련 세트). 외부 검증 세트는 data_ext/sets")
ap.add_argument("--cmd", default=f"{sys.executable} {ROOT}/run_s2.py --images '{{images}}' --out '{{out}}' --debug '{{debug}}'")
ap.add_argument("--workers", type=int, default=5)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
SETS = Path(a.sets_dir) if a.sets_dir else DATA / "sets"
ids = a.sets or sorted(p.name for p in SETS.iterdir() if (p / "public" / "images").is_dir())
rows = {}
for sid in ids:
    png, dbg = out / f"{sid}.png", out / f"{sid}.debug.json"
    cmd = a.cmd.format(images=SETS / sid / "public" / "images", out=png, debug=dbg)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    sec = time.perf_counter() - t0
    (out / f"{sid}.log").write_text(p.stdout + p.stderr)
    rows[sid] = {"set": sid, "wall_sec": round(sec, 2), "rc": p.returncode}
    print(sid, "rc", p.returncode, f"{sec:.1f}s", flush=True)


def score(sid):
    png = out / f"{sid}.png"
    if not png.exists():
        return sid
    js = out / f"{sid}.json"
    subprocess.run([sys.executable, str(ROOT / "score_fast.py"), "--set", str(SETS / sid), "--pred", str(png),
                    "--json", str(js)], capture_output=True)
    return sid


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(score, ids))

for sid in ids:
    r = rows[sid]
    js, dbg = out / f"{sid}.json", out / f"{sid}.debug.json"
    tp = json.loads((SETS / sid / "hidden" / "true_poses.json").read_text())  # 진단 전용
    truth_slot = {s["image"]: k for k, s in enumerate(tp["shots"])}
    if js.exists():
        s = json.loads(js.read_text()); r.update({k: s.get(k) for k in ("score", "psnr", "lpips", "tilt_deg", "seam_ratio")})
    else:
        r["score"] = 0.0
    if dbg.exists():
        d = json.loads(dbg.read_text())
        asg = d["assignment"]
        r.update({"registered": d["registered"], "hfov_est": round(d["hfov_est"], 3), "hfov_true": round(tp["hfov_deg"], 3),
                  "hfov_err": round(d["hfov_est"] - tp["hfov_deg"], 3),
                  "slot_acc": round(sum(truth_slot[n] == t for n, t in asg.items()) / max(len(asg), 1), 3),
                  "pipe_sec": d["total_sec"]})
    print(json.dumps(r, ensure_ascii=False))
ok = [r for r in rows.values() if r.get("score") is not None]
print(f"== 평균 품질 {np.mean([r['score'] for r in ok]):.2f}  PSNR {np.mean([r['psnr'] for r in ok if r.get('psnr')]):.2f}"
      f"  LPIPS {np.mean([r['lpips'] for r in ok if r.get('lpips') is not None]):.4f}"
      f"  평균 시간 {np.mean([r['wall_sec'] for r in rows.values()]):.1f}s  n={len(ok)}")
(out / "summary.json").write_text(json.dumps(list(rows.values()), indent=2, ensure_ascii=False))
