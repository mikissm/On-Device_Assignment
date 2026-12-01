"""Measure native TensorRT inference on Jetson sets, starting a fresh process for each trial."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

from validate import ROOT, png_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", action="append", required=True, metavar="NAME=IMAGES")
    ap.add_argument("--backends", choices=["tensorrt"], default="tensorrt")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.repeats < 1:
        ap.error("--repeats must be positive")
    cases = []
    for spec in a.case:
        name, sep, location = spec.partition("=")
        if not sep or Path(name).name != name or not Path(location).is_dir():
            ap.error("invalid case: "+spec)
        cases.append((name, Path(location)))
    a.out.mkdir(parents=True, exist_ok=True)
    columns = ["set", "trial", "requested", "actual", "matcher", "device", "ok", "wall_sec", "registered",
               "model_load", "rootsift", "superpoint", "lightglue", "geometry", "place", "render"]
    outfile = a.out/"summary.csv"
    if outfile.exists():
        ap.error("Use a new output directory for this benchmark.")
    with outfile.open("x", newline="") as summary:
        writer = csv.DictWriter(summary, columns)
        writer.writeheader()
        for trial in range(a.repeats):
            for name, images in cases:
                backend = a.backends
                tag = a.out/f"{name}.{trial+1}.{backend}"
                png, debug = Path(str(tag)+".png"), Path(str(tag)+".json")
                start = time.monotonic()
                with Path(str(tag)+".log").open("w") as log:
                    process = subprocess.run([ROOT/"build/run_s2", "--images", images, "--out", png,
                                              "--debug", debug, "--backend", backend],
                                             stdout=log, stderr=subprocess.STDOUT)
                elapsed = time.monotonic()-start
                d = json.loads(debug.read_text()) if debug.exists() else {}
                ok = (process.returncode == 0 and png_ok(png) and d.get("backend") == backend and
                      d.get("device") == "cuda" and d.get("matcher") == "hybrid")
                row = dict(set=name, trial=trial+1, requested=backend, actual=d.get("backend"),
                           matcher=d.get("matcher"), device=d.get("device"), ok=ok, wall_sec=round(elapsed,4),
                           registered=d.get("registered"))
                row.update({k: v for k, v in d.get("timing", {}).items() if k in columns})
                writer.writerow(row); summary.flush()
                print(name, backend, d.get("backend"), round(elapsed,2), d.get("registered"), flush=True)
                if not ok:
                    raise SystemExit(f"Requested backend failed for {name}: see {tag}.log")


if __name__ == "__main__":
    main()
