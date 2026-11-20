"""추정 포즈를 정답과 대조(전역 회전 정렬 후 사진별 오차). hidden/true_poses.json 을 읽는 진단 전용.
사용: python diag_poses.py <set id> <runs 폴더>   (runs/<폴더>/<set>.debug.json 의 poses 필요)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent))
from erp_pano.geom import load_json, DATA, pose_to_R
sid, run = sys.argv[1], sys.argv[2]
d = json.load(open(Path("runs") / run / f"{sid}.debug.json"))
tp = load_json(DATA / "sets" / sid / "hidden" / "true_poses.json")
Rt = {s["image"]: pose_to_R(s["yaw_deg"], s["pitch_deg"], s["roll_deg"]) for s in tp["shots"]}
slot = {s["image"]: k for k, s in enumerate(tp["shots"])}
est = {n: np.array(R) for n, R in d["poses"].items()}
common = [n for n in est if n in Rt]
# 전역 회전 G: est ≈ G true (chordal mean)
M = sum(est[n] @ Rt[n].T for n in common)
U, _, Vt = np.linalg.svd(M); G = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
rows = []
for n in common:
    e = np.degrees(np.linalg.norm(Rot.from_matrix(G.T @ est[n] @ Rt[n].T.T @ np.eye(3)).as_rotvec())) if False else \
        np.degrees(np.linalg.norm(Rot.from_matrix(Rt[n].T @ G.T @ est[n]).as_rotvec()))
    rows.append((e, n, slot[n], n in d.get("assignment", {}) ))
rows.sort(reverse=True)
print(f"{sid} {run}: 전역 정렬 후 사진별 회전 오차(°) — 평균 {np.mean([r[0] for r in rows]):.2f}, 중앙 {np.median([r[0] for r in rows]):.2f}, 최대 {rows[0][0]:.2f}")
print(" 큰 순 상위 8: (오차°, 사진, 진짜 슬롯, 매칭으로 등록됨)")
for r in rows[:8]: print("  ", round(r[0], 2), r[1], r[2], r[3])
