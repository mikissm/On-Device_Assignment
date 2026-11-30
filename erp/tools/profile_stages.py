"""단계 내부 세부 계측(진단 전용, hidden/ 을 읽지 않는다): 시작·모델 로딩·SuperPoint·번들 조정이 시간을 어디에 쓰는지 본다.
사용: cd erp && python tools/profile_stages.py --images <set>/public/images --out prof_stages.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))
R = {}


def tick(name, t0):
    R[name] = round(time.perf_counter() - t0, 3)
    return time.perf_counter()


t = time.perf_counter()
import numpy as np  # noqa: E402
import cv2  # noqa: E402
t = tick("import_numpy_cv2", t)
import torch  # noqa: E402
t = tick("import_torch", t)
import scipy.optimize  # noqa: E402,F401
import scipy.spatial.transform  # noqa: E402,F401
t = tick("import_scipy", t)
from erp_pano import pipeline as P  # noqa: E402
t = tick("import_pipeline", t)

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

names, imgs = P.load_images(a.images)
n = len(imgs)
h, w = imgs[0].shape[:2]
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
t = tick("cuda_init", time.perf_counter())

# SuperPoint: 모델 로딩 / 첫 이미지(예열) / 나머지 이미지당 시간
from lightglue import SuperPoint  # noqa: E402
from lightglue.utils import numpy_image_to_torch  # noqa: E402
t = time.perf_counter()
ext = SuperPoint(max_num_keypoints=2048).eval().to("cuda")
torch.cuda.synchronize()
t = tick("superpoint_model_load", t)
per = []
with torch.inference_mode():
    for im in imgs:
        t0 = time.perf_counter()
        x = numpy_image_to_torch(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            f = ext.extract(x)
        _ = f["keypoints"][0].float().cpu().numpy()
        torch.cuda.synchronize()
        per.append(time.perf_counter() - t0)
R["superpoint_first_image"] = round(per[0], 3)
R["superpoint_per_image_rest_mean"] = round(float(np.mean(per[1:])), 3)
R["superpoint_total_24"] = round(float(sum(per)), 3)

# LightGlue 모델 로딩
from lightglue import LightGlue  # noqa: E402
t = time.perf_counter()
mt = LightGlue(features="superpoint").eval().to("cuda")
torch.cuda.synchronize()
t = tick("lightglue_model_load", t)

# 번들 조정: 호출 횟수와 잔차 한 번의 시간
kp_s, descs = P.extract_sift(imgs)
kps_l, feats = P.extract_superpoint(imgs)
m_s = P.match_all(descs)
m_l = P.match_lightglue(feats)
kps = [np.vstack([x, y]) for x, y in zip(kp_s, kps_l)]
matches = {}
for key in set(m_s) | set(m_l):
    i, j = key
    qi, qj = [], []
    if key in m_s:
        qi.append(m_s[key][0]); qj.append(m_s[key][1])
    if key in m_l:
        qi.append(m_l[key][0] + len(kp_s[i])); qj.append(m_l[key][1] + len(kp_s[j]))
    matches[key] = (np.concatenate(qi), np.concatenate(qj))
res = P.pairwise_rotations(kps, matches, (h, w), (74,))
edges = {k: v for k, v in res[74].items() if P.edge_ok(k, v, matches, 15, 0.3)}
edges, _ = P.gate_edges_by_pattern(edges, n)
Rloc, comps = P.init_rotations(edges, n)
comp = comps[0]
G, asg, plan = P.assign_slots(Rloc, comp)
reg = sorted(i for i in comp if i in asg)
Rw0 = {i: G @ Rloc[i] for i in reg}
import cProfile  # noqa: E402
import pstats  # noqa: E402
pr = cProfile.Profile()
t = time.perf_counter()
pr.enable()
Rw, hfov, ba = P.bundle_adjust(Rw0, reg, edges, asg, (h, w), 74, kps)
pr.disable()
R["ba_total_profiled"] = round(time.perf_counter() - t, 3)
R["ba_nfev"] = ba["nfev"]
R["ba_matches"] = ba["matches"]
st = pstats.Stats(pr)
top = sorted(st.stats.items(), key=lambda kv: -kv[1][3])[:12]
R["ba_top_cumtime"] = [[f"{k[2]}:{Path(k[0]).name}:{k[1]}", v[1], round(v[3], 3)] for k, v in top]
R["total_process_sec"] = round(time.perf_counter() - T_PROC, 3)
Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in R.items() if k != "ba_top_cumtime"}, ensure_ascii=False, indent=1))
for r in R["ba_top_cumtime"]:
    print(r)
