"""Verify fallbacks on the native executable using public images from one normal set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from validate import ROOT, png_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=["tensorrt"], default="tensorrt")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("gpu_unavailable", "nocuda", "sift", "cpu", 1.0),
        ("matcher_exception", "hybrid_exc", "sift", "cuda", 1.0),
        ("matcher_timeout", "hybrid_hang,sift_exc", "nominal", "cuda", 0.1),
        ("cpu_nominal", "nocuda,sift_exc", "nominal", "cpu", 1.0),
        ("gray", "all_exc", "gray", "none", 1.0),
        ("missing_engine", "", "sift", "cuda", 1.0),
    ]
    results = []
    for name, fault, expected, device, scale in cases:
        png, debug = args.out/(name+".png"), args.out/(name+".json")
        env = dict(os.environ, ERP_FAULT=fault, ERP_TIME_SCALE=str(scale))
        with TemporaryDirectory(dir=args.out) as tmp:
            if name == "missing_engine":
                source = Path(os.environ.get("ERP_MODEL_DIR", ROOT/"models")).resolve()
                fake = Path(tmp).resolve()
                (fake/"trt").mkdir()
                for asset in (source / "trt").iterdir():
                    if asset.name != "superpoint.engine":
                        (fake / "trt" / asset.name).symlink_to(asset)
                env["ERP_MODEL_DIR"] = str(fake)
            with (args.out/(name+".log")).open("w") as f:
                proc = subprocess.run([ROOT/"build/run_s2", "--images", args.images, "--out", png,
                                       "--debug", debug, "--backend", args.backend],
                                      env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
        info = json.loads(debug.read_text())
        trail = info["fallback_trail"]
        with png.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        ok = (proc.returncode == 0 and info["matcher"] == expected and info["device"] == device and png_ok(png))
        with Image.open(png) as image:
            image.load()
            extrema = image.getextrema()
            ok &= image.mode == "RGB" and image.size == (2048, 1024)
            if expected == "gray":
                ok &= extrema == ((128, 128),) * 3
            else:
                ok &= any(lo < hi for lo, hi in extrema)
        if name == "missing_engine":
            ok &= (info.get("backend") == "none" and trail[0].get("backend") == args.backend
                   and trail[0]["rc"] != 0 and trail[-1]["rc"] == 0)
        if name == "matcher_timeout":
            ok &= any(t["rc"] == 124 for t in trail)
        if name == "gpu_unavailable":
            ok &= [t["rc"] for t in trail[:2]] == [3, 3] and info["registered"] >= 4
        results.append(dict(case=name, passed=ok, matcher=info["matcher"], device=info["device"],
                            backend=info.get("backend"), registered=info["registered"], wall_sec=info["wall_sec"], trail=trail, sha256=digest))
        print(name, ok, info["wall_sec"], flush=True)
    (args.out/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
