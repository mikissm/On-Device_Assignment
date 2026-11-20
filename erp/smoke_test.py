"""로컬 환경 스모크 테스트 (Jetson 호환 검증 아님).

실행: ./run_smoke.sh   (TORCH_HOME 고정 + 오프라인 강제)
hidden/ 은 읽지 않는다. 입력은 sets/<id>/public/images 의 사진뿐이다.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TORCH_HOME = ROOT / "models" / "torch_home"
assert os.environ.get("TORCH_HOME") == str(TORCH_HOME), "run_smoke.sh 로 실행하세요 (TORCH_HOME 고정 필요)"
sys.path.insert(0, str(ROOT / "third_party" / "LightGlue"))

import cv2
import numpy as np
import torch

results = {}
ok_all = True


def record(name, ok, **info):
    global ok_all
    ok_all &= bool(ok)
    results[name] = {"ok": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info, ensure_ascii=False)}", flush=True)


# ---------------------------------------------------------------- 1. GPU
dev = torch.device("cuda")
t0 = time.perf_counter()
a = torch.randn(2048, 2048, device=dev)
b = a @ a
torch.cuda.synchronize()
record("gpu_tensor", bool(torch.isfinite(b).all()),
       torch_version=torch.__version__, cuda=torch.version.cuda,
       device=torch.cuda.get_device_name(0), sec=round(time.perf_counter() - t0, 3))

# ---------------------------------------------------------------- 2. 사진 선택 (겹치는 쌍)
images_dir = ROOT / "data" / "Jetson ERP" / "sets" / "t01" / "public" / "images"
paths = sorted(images_dir.glob("*.jpg"))
assert len(paths) == 24, len(paths)
imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
assert all(i is not None and i.shape == (648, 864, 3) for i in imgs)

# ---------------------------------------------------------------- 3. OpenCV SIFT: 전 사진, 쌍별 인라이어로 겹침 판정
sift = cv2.SIFT_create(nfeatures=2000)
t0 = time.perf_counter()
feats = []
for im in imgs:
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    kp, des = sift.detectAndCompute(g, None)
    feats.append((np.array([k.pt for k in kp], np.float32), des))
t_sift = time.perf_counter() - t0
bf = cv2.BFMatcher(cv2.NORM_L2)


def sift_inliers(i, j):
    (pi, di), (pj, dj) = feats[i], feats[j]
    if di is None or dj is None or len(di) < 8 or len(dj) < 8:
        return 0
    m = [x for x, y in bf.knnMatch(di, dj, k=2) if x.distance < 0.8 * y.distance]
    if len(m) < 8:
        return 0
    src = pi[[x.queryIdx for x in m]]
    dst = pj[[x.trainIdx for x in m]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return int(mask.sum()) if mask is not None else 0


best = (0, None)
for i in range(24):
    for j in range(i + 1, 24):
        n = sift_inliers(i, j)
        if n > best[0]:
            best = (n, (i, j))
n_sift, (pi_, pj_) = best
kp_counts = [len(f[0]) for f in feats]
record("opencv_sift", n_sift >= 30 and min(kp_counts) >= 0,
       opencv=cv2.__version__, extract_24_sec=round(t_sift, 3),
       kp_min_median_max=[int(min(kp_counts)), int(np.median(kp_counts)), int(max(kp_counts))],
       best_pair=[paths[pi_].name, paths[pj_].name], best_pair_inliers=n_sift,
       note="겹침 판정은 SIFT+RANSAC 인라이어(>=30). 비중첩 쌍의 매칭 부족은 환경 오류가 아님")

# ---------------------------------------------------------------- 4. SuperPoint + LightGlue (FP32, 로컬 가중치)
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch

torch.cuda.reset_peak_memory_stats()
hub_ckpt = Path(torch.hub.get_dir()) / "checkpoints"
used_weights = {n: str(hub_ckpt / n) for n in ("superpoint_v1.pth", "superpoint_lightglue_v0-1_arxiv.pth")}
for n, p in used_weights.items():
    assert Path(p).is_file(), f"가중치 없음: {p}"

t0 = time.perf_counter()
extractor = SuperPoint(max_num_keypoints=1024).eval().to(dev)
matcher = LightGlue(features="superpoint").eval().to(dev)
torch.cuda.synchronize()
t_load = time.perf_counter() - t0


def to_t(im):
    return numpy_image_to_torch(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to(dev)


@torch.inference_mode()
def run_pair(i, j, extractor, matcher, dtype=None):
    f0 = extractor.extract(to_t(imgs[i]))
    f1 = extractor.extract(to_t(imgs[j]))
    out = matcher({"image0": f0, "image1": f1})
    torch.cuda.synchronize()
    return f0, f1, out


run_pair(pi_, pj_, extractor, matcher)  # warm-up
torch.cuda.synchronize()
t0 = time.perf_counter()
f0, f1, out = run_pair(pi_, pj_, extractor, matcher)
t_inf = time.perf_counter() - t0
m = out["matches"][0]
sc = out["scores"][0]
k0 = f0["keypoints"][0][m[:, 0]].float().cpu().numpy()
k1 = f1["keypoints"][0][m[:, 1]].float().cpu().numpy()
H, mask = cv2.findHomography(k0, k1, cv2.RANSAC, 4.0) if len(m) >= 8 else (None, None)
n_inl = int(mask.sum()) if mask is not None else 0
shapes = {"keypoints0": list(f0["keypoints"].shape), "descriptors0": list(f0["descriptors"].shape),
          "keypoint_scores0": list(f0["keypoint_scores"].shape), "matches": list(m.shape), "scores": list(sc.shape)}
finite = all(bool(torch.isfinite(x.float()).all()) for x in
             (f0["keypoints"], f0["descriptors"], f0["keypoint_scores"], f1["keypoints"], sc))
in_range = bool((k0[:, 0] >= 0).all() and (k0[:, 0] <= 864).all() and (k0[:, 1] >= 0).all() and (k0[:, 1] <= 648).all())
record("superpoint_lightglue_fp32",
       finite and in_range and len(m) >= 30 and n_inl >= 30 and f0["keypoints"].shape[-1] == 2
       and f0["descriptors"].shape[-1] == 256,
       pair=[paths[pi_].name, paths[pj_].name], shapes=shapes, n_matches=int(len(m)), n_homography_inliers=n_inl,
       score_min_mean=[round(float(sc.min()), 3), round(float(sc.mean()), 3)],
       load_sec=round(t_load, 3), infer_pair_sec=round(t_inf, 4),
       peak_gpu_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1), weights=used_weights)

# ---------------------------------------------------------------- 5. FP16 (별도 비교, 필수 아님)
try:
    torch.cuda.reset_peak_memory_stats()
    # 모델 .half() 직접 변환은 SuperPoint 의 grid_sample(좌표 FP32 vs 입력 FP16) 에서 dtype 불일치로 실패한다.
    # 공식 구현을 수정하지 않고 FP32 가중치 + autocast(FP16) 로 비교한다.
    ext16, mat16 = extractor, matcher

    @torch.inference_mode()
    def run16(i, j):
        with torch.autocast("cuda", dtype=torch.float16):
            f0 = ext16.extract(to_t(imgs[i]))
            f1 = ext16.extract(to_t(imgs[j]))
            o = mat16({"image0": f0, "image1": f1})
        torch.cuda.synchronize()
        return f0, f1, o

    run16(pi_, pj_)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    g0, g1, o16 = run16(pi_, pj_)
    t16 = time.perf_counter() - t0
    m16 = o16["matches"][0]
    q0 = g0["keypoints"][0][m16[:, 0]].float().cpu().numpy()
    q1 = g1["keypoints"][0][m16[:, 1]].float().cpu().numpy()
    H16, mk16 = cv2.findHomography(q0, q1, cv2.RANSAC, 4.0) if len(m16) >= 8 else (None, None)
    n16 = int(mk16.sum()) if mk16 is not None else 0
    fin16 = all(bool(torch.isfinite(x.float()).all()) for x in (g0["keypoints"], g0["descriptors"], o16["scores"][0]))
    record("superpoint_lightglue_fp16", fin16 and n16 >= 30,
           n_matches=int(len(m16)), n_homography_inliers=n16, infer_pair_sec=round(t16, 4),
           peak_gpu_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
           vs_fp32={"matches": int(len(m)), "inliers": n_inl, "sec": round(t_inf, 4)})
except Exception as e:  # FP16 은 환경 필수 항목이 아니므로 실패해도 FP32 결과를 가리지 않게 별도 기록
    record("superpoint_lightglue_fp16", False, error=repr(e))

# ---------------------------------------------------------------- 6. LPIPS (alex, 로컬 backbone)
import lpips

t0 = time.perf_counter()
lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
t_lp_load = time.perf_counter() - t0
x = torch.from_numpy(imgs[0][..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 127.5 - 1
y = torch.from_numpy(imgs[1][..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 127.5 - 1
with torch.inference_mode():
    same = float(lp(x, x))
    diff = float(lp(x, y))
record("lpips_alex", abs(same) < 1e-6 and diff > 0.01 and np.isfinite(diff),
       same_image=round(same, 8), different_image=round(diff, 4), load_sec=round(t_lp_load, 3),
       backbone=str(hub_ckpt / "alexnet-owt-7be5be79.pth"))

# ---------------------------------------------------------------- 요약
summary = {"all_ok": ok_all, "results": results}
(ROOT / "smoke_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nALL_OK" if ok_all else "\nSOME_FAILED", flush=True)
sys.exit(0 if ok_all else 1)
