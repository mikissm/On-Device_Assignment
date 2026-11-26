"""속도 최적화용 세부 계측(진단 전용, hidden/ 을 읽지 않는다).
세트마다: 쌍 개수, LightGlue 쌍당 시간, 화각별 RANSAC 시간, 최종 간선과 SIFT 매칭 수의 관계(B: 쌍 줄이기 기준 후보).
사용: cd erp && python tools/profile_pairs.py --images <set>/public/images --out prof.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from erp_pano import pipeline as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def sync():
    torch.cuda.synchronize()


names, imgs = P.load_images(a.images)
n = len(imgs)
h, w = imgs[0].shape[:2]
kp_s, descs = P.extract_sift(imgs)
m_s = P.match_all(descs)
kp_l, feats = P.extract_superpoint(imgs)
sync()

# LightGlue 쌍별 시간
from lightglue import LightGlue  # noqa: E402

mt = LightGlue(features="superpoint").eval().to("cuda")
pair_t, m_l = {}, {}
with torch.inference_mode():
    for i in range(n):
        for j in range(i + 1, n):
            sync(); t = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                o = mt({"image0": feats[i], "image1": feats[j]})
            m = o["matches"][0]
            k = m.cpu().numpy()
            sync(); pair_t[(i, j)] = time.perf_counter() - t
            if len(k) >= 12:
                m_l[(i, j)] = (k[:, 0], k[:, 1])

kps = [np.vstack([x, y]) for x, y in zip(kp_s, kp_l)]
matches = {}
for key in set(m_s) | set(m_l):
    i, j = key
    qi, qj = [], []
    if key in m_s:
        qi.append(m_s[key][0]); qj.append(m_s[key][1])
    if key in m_l:
        qi.append(m_l[key][0] + len(kp_s[i])); qj.append(m_l[key][1] + len(kp_s[j]))
    matches[key] = (np.concatenate(qi), np.concatenate(qj))

# 화각별 RANSAC 시간
grid = (72, 73, 74, 75, 76, 77)
ransac_t, res = {}, {}
for hf in grid:
    t = time.perf_counter()
    res.update(P.pairwise_rotations(kps, matches, (h, w), (hf,)))
    ransac_t[hf] = time.perf_counter() - t
hf, hs = P.best_hfov(res, matches, 15, 0.3)
edges = {k for k, v in res[hf].items() if P.edge_ok(k, v, matches, 15, 0.3)}

rows = []
for (i, j), dt in pair_t.items():
    rows.append({"pair": [i, j], "lg_sec": round(dt, 4), "n_lg": int(len(m_l[(i, j)][0])) if (i, j) in m_l else 0,
                 "n_sift": int(len(m_s[(i, j)][0])) if (i, j) in m_s else 0, "edge": (i, j) in edges})
good = [r for r in rows if r["edge"]]
bad = [r for r in rows if not r["edge"]]
pct = lambda v, q: float(np.percentile(v, q)) if len(v) else None
summ = {
    "n_images": n, "n_pairs": len(rows), "n_edges": len(good), "hf": hf,
    "lg_total": round(sum(r["lg_sec"] for r in rows), 2), "lg_mean_ms": round(1000 * np.mean([r["lg_sec"] for r in rows]), 1),
    "lg_edge_total": round(sum(r["lg_sec"] for r in good), 2),
    "ransac_sec": {str(k): round(v, 2) for k, v in ransac_t.items()}, "ransac_total": round(sum(ransac_t.values()), 2),
    "sift_n_edge_p0_p5_p50": [pct([r["n_sift"] for r in good], q) for q in (0, 5, 50)],
    "sift_n_nonedge_p50_p95_max": [pct([r["n_sift"] for r in bad], q) for q in (50, 95, 100)],
    "lg_n_edge_p0_p5_p50": [pct([r["n_lg"] for r in good], q) for q in (0, 5, 50)],
}
# 기준별: SIFT 매칭 수가 T 이상인 쌍만 돌리면 간선을 몇 개 놓치고 LightGlue 시간이 얼마나 줄어드나
cut = {}
for T in (0, 5, 8, 12, 16, 20, 30):
    keep = [r for r in rows if r["n_sift"] >= T]
    cut[str(T)] = {"pairs": len(keep), "edges_kept": sum(r["edge"] for r in keep), "edges_total": len(good),
                   "lg_sec": round(sum(r["lg_sec"] for r in keep), 2)}
summ["sift_threshold"] = cut
Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False))
print(json.dumps(summ, ensure_ascii=False, indent=1))
