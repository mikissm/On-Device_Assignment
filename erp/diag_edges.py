"""쌍(간선)별 회전 추정 오차를 정답과 대조하는 진단 도구. hidden/true_poses.json 을 읽는다(진단 전용).
사용: python diag_edges.py <set id> <sift|lightglue>
출력: 틀린 간선(>3°)과 맞는 간선의 통계(인라이어 수, 비율, 공간 분포) 비교
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from erp_pano import pipeline as P
from erp_pano.geom import load_json, DATA, pose_to_R

sid, matcher = sys.argv[1], sys.argv[2]
names, imgs = P.load_images(DATA / "sets" / sid / "public" / "images")
tp = load_json(DATA / "sets" / sid / "hidden" / "true_poses.json")
Rt = {s["image"]: pose_to_R(s["yaw_deg"], s["pitch_deg"], s["roll_deg"]) for s in tp["shots"]}
h, w = imgs[0].shape[:2]
if matcher == "lightglue":
    kps, f = P.extract_superpoint(imgs); matches = P.match_lightglue(f)
else:
    kps, d = P.extract_sift(imgs); matches = P.match_all(d)
res = P.pairwise_rotations(kps, matches, (h, w), [round(tp["hfov_deg"])])
cur = next(iter(res.values()))
rows = []
for (i, j), (R, qi, qj) in cur.items():
    Rij_true = Rt[names[j]].T @ Rt[names[i]]
    err = np.degrees(np.linalg.norm(Rot.from_matrix(R @ Rij_true.T).as_rotvec()))
    pts = kps[i][qi]
    spread = (np.ptp(pts[:, 0]) / w) * (np.ptp(pts[:, 1]) / h) if len(pts) > 1 else 0
    rows.append((err, len(qi), len(qi) / len(matches[(i, j)][0]), spread, len(matches[(i, j)][0])))
rows = np.array(rows)
np.save(f"/tmp/claude-1000/edges_{matcher}_{sid}.npy", rows)
bad = rows[:, 0] > 3.0
print(f"{sid} {matcher}: 간선 {len(rows)}개, 틀린 간선(>3°) {int(bad.sum())}개")
for name, m in (("맞는 간선", ~bad), ("틀린 간선", bad)):
    if m.sum():
        r = rows[m]
        print(f"  {name}: n={int(m.sum())} 인라이어 수 중앙/최소 {np.median(r[:,1]):.0f}/{r[:,1].min():.0f}  비율 중앙/최소 {np.median(r[:,2]):.2f}/{r[:,2].min():.2f}  분포(bbox면적) 중앙/최소 {np.median(r[:,3]):.2f}/{r[:,3].min():.2f}")
if bad.sum():
    o = rows[bad]; o = o[np.argsort(-o[:, 1])][:8]
    print("  틀린 간선 상위(인라이어 순): [오차°, 인라이어, 비율, 분포]")
    for r in o: print("   ", [round(float(x), 2) for x in r[:4]])
