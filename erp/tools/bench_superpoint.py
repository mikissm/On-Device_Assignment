"""SuperPoint 속도 실험(진단 전용): 파이프라인과 같은 순서(SIFT → 매칭 → SuperPoint)로 콜드 시간을 재고, autocast / half / 배치 / cudnn.benchmark 를 비교한다."""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_home"))
import cv2, numpy as np, torch  # noqa: E402
from erp_pano import pipeline as P  # noqa: E402
from lightglue import SuperPoint  # noqa: E402
from lightglue.utils import numpy_image_to_torch  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); a = ap.parse_args()
names, imgs = P.load_images(a.images)
t = time.perf_counter(); kp, d = P.extract_sift(imgs); print("sift", round(time.perf_counter() - t, 2))
t = time.perf_counter(); P.match_all(d); torch.cuda.synchronize(); print("match(+cuda init)", round(time.perf_counter() - t, 2))
t = time.perf_counter(); P.extract_superpoint(imgs); print("pipeline extract_superpoint (cold)", round(time.perf_counter() - t, 2))
t = time.perf_counter(); P.extract_superpoint(imgs); print("pipeline extract_superpoint (2nd)", round(time.perf_counter() - t, 2))

def run(name, half=False, batch=1, bench=False):
    torch.backends.cudnn.benchmark = bench
    ext = SuperPoint(max_num_keypoints=2048).eval().to("cuda")
    if half: ext = ext.half()
    xs = [numpy_image_to_torch(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to("cuda") for im in imgs]
    def go():
        out = []
        with torch.inference_mode():
            for i in range(0, len(xs), batch):
                x = torch.stack(xs[i:i + batch])
                if half: x = x.half()
                with torch.autocast("cuda", dtype=torch.float16, enabled=not half):
                    f = ext.extract(x)
                out.append(f["keypoints"].float().cpu().numpy())
        torch.cuda.synchronize(); return out
    t = time.perf_counter(); go(); c = time.perf_counter() - t
    t = time.perf_counter(); o = go(); w = time.perf_counter() - t
    n = int(sum(len(k[0]) if k.ndim == 3 else len(k) for k in o))
    print(f"{name:28s} first {c:5.2f}s  warm {w:5.2f}s  ({1000*w/len(xs):.0f} ms/img)")
run("autocast b1"); run("autocast b1 benchmark", bench=True); run("half b1", half=True); run("half b1 benchmark", half=True, bench=True)
run("autocast b4", batch=4); run("half b4", half=True, batch=4)
