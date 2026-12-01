"""Run the native executable on public inputs and record paired Jetson timings.

Use score_fast.py to evaluate saved images separately.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["set", "exit_code", "png_ok", "matcher", "device", "backend", "registered", "placed", "cpp_wall_sec",
          "python_wall_sec", "cpp_hfov", "python_hfov", "python_registered", "common_slots",
          "identical_slots", "matching_sec", "geometry_sec", "place_sec", "render_sec",
          "model_load_sec", "rootsift_sec", "superpoint_sec", "lightglue_sec"]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def png_ok(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        header = f.read(26)
    return (len(header) == 26 and header[:8] == b"\x89PNG\r\n\x1a\n" and
            header[12:16] == b"IHDR" and struct.unpack(">IIBB", header[16:26]) == (2048, 1024, 8, 2))


def run(args, folder):
    name = folder.name
    prefix = args.out / name
    png = prefix.with_suffix(".png")
    debug_path = prefix.with_suffix(".debug.json")
    start = time.monotonic()
    with prefix.with_suffix(".log").open("w") as log:
        rc = subprocess.run([args.binary, "--images", folder / "public/images", "--out", png,
                             "--debug", debug_path, "--backend", args.backend], stdout=log, stderr=subprocess.STDOUT).returncode
    wall_sec = round(time.monotonic()-start, 4)
    debug = json.loads(debug_path.read_text()) if debug_path.is_file() else {}
    ref = {}
    if args.reference_dir:
        ref_path = args.reference_dir / f"{args.reference_prefix}{name}.debug.json"
        if ref_path.is_file():
            ref = json.loads(ref_path.read_text())
    slots, old_slots = debug.get("assignment", {}), ref.get("assignment", {})
    common = slots.keys() & old_slots.keys()
    row = dict(set=name, exit_code=rc, png_ok=png_ok(png), matcher=debug.get("matcher"),
               device=debug.get("device"), backend=debug.get("backend"), registered=debug.get("registered"), placed=debug.get("placed"),
               cpp_wall_sec=wall_sec, python_wall_sec=ref.get("wall_sec"), cpp_hfov=debug.get("hfov_est"),
               python_hfov=ref.get("hfov_est"), python_registered=ref.get("registered"),
               common_slots=len(common) if ref else None,
               identical_slots=sum(slots[k] == old_slots[k] for k in common) if ref else None)
    for k in ("matching","geometry","place","render","model_load","rootsift","superpoint","lightglue"):
        row[k+"_sec"] = debug.get("timing", {}).get(k)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sets", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--binary", type=Path, default=ROOT/"build/run_s2")
    ap.add_argument("--backend", choices=["tensorrt"], default="tensorrt")
    ap.add_argument("--reference-dir", type=Path)
    ap.add_argument("--reference-prefix", default="")
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    folders = sorted(p for p in args.sets.iterdir() if (p/"public/images").is_dir())
    if args.only:
        ids = set(args.only)
        folders = [p for p in folders if p.name in ids]
        if ids != {p.name for p in folders}:
            raise SystemExit("일부 요청한 세트를 찾지 못했습니다.")
    if not folders:
        raise SystemExit("입력 세트가 없습니다.")
    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(os.environ.get("ERP_MODEL_DIR", ROOT/"models"))
    paths = [args.binary, args.binary.parent/"erp_worker"]
    engines = model_dir / "trt"
    assets = [engines / "superpoint.engine", engines / "lightglue_heads.bin"]
    assets.extend(engines / f"lightglue_{i}.engine" for i in range(9))
    binary_hashes = {p.name: sha256(p) for p in paths}
    model_hashes = {str(p.relative_to(model_dir)): sha256(p) for p in assets}
    manifest = {"sha256": {**binary_hashes, **model_hashes}, "sets": str(args.sets.resolve()),
                "backend": args.backend, "reference_dir": str(args.reference_dir or ""),
                "reference_prefix": args.reference_prefix,
                "environment": {k: os.getenv(k) for k in ["ERP_MODEL_DIR","ERP_RANSAC","ERP_FAULT","ERP_TIME_SCALE"]}}
    record = args.out/"manifest.json"
    if record.exists() and json.loads(record.read_text()) != manifest:
        raise SystemExit("실행 조건이 변경되었습니다. 별도 출력 폴더를 사용하세요.")
    record.write_text(json.dumps(manifest, indent=2)+"\n")
    summary = args.out/"summary.csv"
    previous = {}
    if summary.is_file():
        with summary.open() as f:
            previous = {r["set"]: r for r in csv.DictReader(f)}
    for folder in folders:
        if folder.name in previous and previous[folder.name]["exit_code"] == "0" and png_ok(args.out/(folder.name+".png")):
            continue
        row = run(args, folder)
        previous[folder.name] = row
        tmp = summary.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(previous.values())
        tmp.replace(summary)
        print(folder.name, row["matcher"], row["registered"], row["cpp_wall_sec"], flush=True)


if __name__ == "__main__":
    main()
