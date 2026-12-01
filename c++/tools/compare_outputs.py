"""Compare native and archived Python PNGs in the same pixel coordinates."""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


def row_spectrum(image):
    # Keep full longitude resolution. Averaging in latitude reduces the FFT work.
    small = cv2.resize(image, (image.shape[1], 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.fft.rfft(gray - gray.mean(axis=1, keepdims=True), axis=1)


def align_yaw(a, b):
    h, w = a.shape[:2]
    corr = np.fft.irfft((row_spectrum(a).conj() * row_spectrum(b)).sum(axis=0), n=w)
    peak = int(np.argmax(corr))
    left, right = corr[(peak-1) % w], corr[(peak+1) % w]
    curvature = left + right - 2*corr[peak]
    offset = float(peak)
    if curvature < 0:
        offset += 0.5 * (left - right) / curvature
    offset = (offset + w/2) % w - w/2
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    aligned = cv2.remap(b, x + np.float32(offset), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return aligned, offset * 360 / w


def compare(candidate, reference):
    a = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
    b = cv2.imread(str(reference), cv2.IMREAD_COLOR)
    if a is None or b is None or a.shape != b.shape:
        raise ValueError(f"PNG를 비교할 수 없습니다: {candidate}, {reference}")
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff*diff, dtype=np.float64))
    aligned, yaw = align_yaw(a, b)
    yaw_mae = float(np.mean(cv2.absdiff(a, aligned), dtype=np.float64))
    return {"python_yaw_offset_deg": round(yaw, 4), "python_yaw_aligned_mae": round(yaw_mae, 4),
            "python_png_mae": round(float(np.mean(np.abs(diff), dtype=np.float64)), 4),
            "python_png_psnr_db": round(10*math.log10(255**2/mse), 3) if mse else "inf"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--reference-prefix", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with (args.runs/"summary.csv").open() as f:
        ids = [r["set"] for r in csv.DictReader(f)]
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["set", "python_png_mae", "python_png_psnr_db", "python_yaw_offset_deg", "python_yaw_aligned_mae"])
        writer.writeheader()
        for name in ids:
            stats = compare(args.runs/(name+".png"), args.reference_dir/(args.reference_prefix+name+".png"))
            writer.writerow({"set": name, **stats})


if __name__ == "__main__":
    main()
