"""LightGlue 속도 실험(진단 전용, hidden/ 을 읽지 않는다). 한 세트에서 설정별 276쌍 매칭 시간과 결과 보존율을 비교한다.
설정: base(현재), thr2/thr3(스레드·CUDA 스트림 동시 실행), nowidth(점 버리기 끔), fixed(점 버리기+일찍 멈추기 끔),
      kp1536/kp1024(SuperPoint 특징점 수 축소).
보존율: 기준선과 같은 화각에서 RANSAC 으로 만든 최종 간선 집합을 비교한다(보존 / 기준선 / 추가).
사용: cd erp && python tools/bench_lightglue.py --images <set>/public/images --out bench.json [--configs base,thr2,...]
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from erp_pano import pipeline as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--configs", default="base,thr2,thr3,nowidth,fixed,kp1536,kp1024")
ap.add_argument("--runs", type=int, default=1, help="설정당 반복 측정 횟수(최소값 사용)")
a = ap.parse_args()

CONF = {  # 이름: (max_kp, LightGlue 인자, 동시 실행 수)
    "base": (2048, {}, 1),
    "thr2": (2048, {}, 2),
    "thr3": (2048, {}, 3),
    "thr4": (2048, {}, 4),
    "thr5": (2048, {}, 5),
    "thr6": (2048, {}, 6),
    "nowidth": (2048, {"width_confidence": -1}, 1),
    "fixed": (2048, {"width_confidence": -1, "depth_confidence": -1}, 1),
    "kp1536": (1536, {}, 1),
    "kp1024": (1024, {}, 1),
}

names, imgs = P.load_images(a.images)
n = len(imgs)
h, w = imgs[0].shape[:2]
kp_s, descs = P.extract_sift(imgs)
m_s = P.match_all(descs)
pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
_feat_cache = {}


def feats_for(max_kp):
    if max_kp not in _feat_cache:
        _feat_cache[max_kp] = P.extract_superpoint(imgs, max_kp=max_kp)
    return _feat_cache[max_kp]


def match_pairs(mt, feats, workers):
    """모든 쌍을 매칭하고 (결과, 걸린 시간) 을 돌려준다."""
    out = {}
    tl = threading.local()

    def one(ij):
        i, j = ij
        if not hasattr(tl, "stream"):
            tl.stream = torch.cuda.Stream()
        with torch.inference_mode(), torch.cuda.stream(tl.stream), torch.autocast("cuda", dtype=torch.float16):
            o = mt({"image0": feats[i], "image1": feats[j]})
            m = o["matches"][0].cpu().numpy()  # 스트림 동기화 포함
        return (i, j), m

    torch.cuda.synchronize()
    t = time.perf_counter()
    if workers == 1:
        res = [one(p) for p in pairs]
    else:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, pairs))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    for k, m in res:
        if len(m) >= 12:
            out[k] = (m[:, 0], m[:, 1])
    return out, dt


def hybrid(kps_l, m_l):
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
    return kps, matches


def edges_at(kps, matches, hf):
    res = P.pairwise_rotations(kps, matches, (h, w), (hf,))
    return {k for k, v in res[hf].items() if P.edge_ok(k, v, matches, 15, 0.3)}


results, base_edges, base_hf, base_counts = {}, None, None, None
for name in a.configs.split(","):
    max_kp, kw, workers = CONF[name]
    kps_l, feats = feats_for(max_kp)
    mt = LightGlue(features="superpoint", **kw).eval().to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):  # 예열
        for (i, j) in pairs[:8]:
            mt({"image0": feats[i], "image1": feats[j]})
    best = None
    for _ in range(a.runs):
        m_l, dt = match_pairs(mt, feats, workers)
        best = dt if best is None else min(best, dt)
    kps, matches = hybrid(kps_l, m_l)
    if base_hf is None:  # 기준선(첫 설정)에서 화각과 간선을 정한다
        res = P.pairwise_rotations(kps, matches, (h, w), (72, 73, 74, 75, 76, 77))
        base_hf, _ = P.best_hfov(res, matches, 15, 0.3)
        base_edges = {k for k, v in res[base_hf].items() if P.edge_ok(k, v, matches, 15, 0.3)}
        base_counts = {k: len(v[0]) for k, v in m_l.items()}
        edges = base_edges
    else:
        edges = edges_at(kps, matches, base_hf)
    cnt = {k: len(v[0]) for k, v in m_l.items()}
    d = [abs(cnt.get(k, 0) - base_counts.get(k, 0)) for k in set(cnt) | set(base_counts)]
    results[name] = {"sec": round(best, 2), "ms_per_pair": round(1000 * best / len(pairs), 1), "pairs_matched": len(m_l),
                     "edges": len(edges), "edges_kept": len(edges & base_edges), "edges_base": len(base_edges),
                     "edges_extra": len(edges - base_edges), "mean_abs_count_diff": round(float(np.mean(d)), 1)}
    print(name, json.dumps(results[name], ensure_ascii=False), flush=True)
    del mt
    torch.cuda.empty_cache()

Path(a.out).write_text(json.dumps({"hf_base": base_hf, "results": results}, ensure_ascii=False, indent=1))
