"""제출용 진입점: 사진 폴더 → ERP PNG. hidden/ 은 읽지 않는다.
사용: python run_s2.py --images <dir> --out <png> [--matcher hybrid|sift|lightglue] [--debug <json>]

안전장치(300초 제한, 실패하면 0점이므로 항상 유효한 2048x1024 PNG 를 남긴다):
  0) 시작 직후 회색 PNG 를 먼저 써 둔다
  1) 부모 프로세스는 torch 를 쓰지 않는다. 자식이 시작할 때 CUDA 를 작은 연산으로 점검하고(실패 시 종료 코드 3) 부모가 한 번 재시도한 뒤 CPU 로 내린다
  2) 실제 처리는 자식 프로세스에서 한다. 시간 예산(HYBRID_DEADLINE 등)을 넘기면 자식을 죽이고 다음 단계로 간다
       cuda:  지정 매처(기본 hybrid) → SIFT → 공칭 포즈 렌더
       cpu :  SIFT → 공칭 포즈 렌더
  3) 자식이 정상 종료해도 등록 사진이 4장 미만이면 실패로 본다(예전엔 GPU 오류가 회색 PNG 로 조용히 통과했다)
  4) 모든 단계가 실패해도 회색 PNG 는 남는다
시험용 고장 주입: ERP_FAULT=hybrid_exc,hybrid_hang,sift_exc,sift_hang,nominal_exc,nocuda,all_exc (쉼표 구분), ERP_TIME_SCALE=0.25
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

T0 = time.perf_counter()
HERE = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(HERE / "models" / "torch_home"))
sys.path.insert(0, str(HERE))

# 시작 시각 기준 마감(초). 제한 300초에서 파이썬·모델 로딩 변동 여유를 둔다.
SCALE = float(os.environ.get("ERP_TIME_SCALE", "1"))  # 시험용: 마감을 비율로 줄인다
DEADLINE = {k: v * SCALE for k, v in {"hybrid": 190.0, "lightglue": 190.0, "sift": 255.0, "sift_cpu": 235.0, "nominal": 285.0}.items()}
MIN_REGISTERED = 4

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--debug", default=None)
ap.add_argument("--matcher", choices=["sift", "lightglue", "hybrid"], default="hybrid")
ap.add_argument("--no_place", action="store_true", help="미등록 사진 광도 배치 끄기(S2 기준선)")
ap.add_argument("--worker", default=None, help="내부용: 자식 프로세스로 실행(매처 이름 또는 nominal)")
a = ap.parse_args()
FAULT = set(filter(None, os.environ.get("ERP_FAULT", "").split(",")))


def _fault(tag):
    if "all_exc" in FAULT or f"{tag}_exc" in FAULT:
        raise RuntimeError(f"고장 주입: {tag}_exc")
    if f"{tag}_hang" in FAULT:
        time.sleep(10_000)


# ---------------------------------------------------------------- 자식(worker)
def worker():
    import numpy as np
    from erp_pano.pipeline import run, save_png_atomic, load_images
    m = a.worker
    out = Path(a.out)
    if os.environ.get("ERP_DEVICE", "cuda") == "cuda":  # CUDA 점검(실패하면 종료 코드 3 으로 부모에게 알린다)
        try:
            import torch
            if "nocuda" in FAULT:
                raise RuntimeError("고장 주입: nocuda")
            x = torch.ones(1024, device="cuda")
            assert float((x * 2).sum()) == 2048.0
        except Exception:
            traceback.print_exc()
            sys.exit(3)
    if m == "nominal":
        _fault("nominal")
        from erp_pano.geom import capture_plan, pose_to_R
        from erp_pano.render import render_erp
        names, imgs = load_images(a.images)
        plan = capture_plan()
        k = min(len(imgs), len(plan))
        Rs = [pose_to_R(y, p, 0.0) for (y, p) in plan[:k]]
        erp = render_erp(imgs[:k], Rs, 74.0, feather_power=0.7)
        save_png_atomic(out, erp)
        info = {"registered": 0, "nominal": True, "total_sec": round(time.perf_counter() - T0, 2), "timing": {}, "hfov_est": 74.0}
    else:
        _fault(m)
        info = run(a.images, out, place=not a.no_place, matcher=m)
        if info["registered"] < MIN_REGISTERED:
            raise RuntimeError(f"등록 사진 {info['registered']}장 < {MIN_REGISTERED}")
    Path(a.debug).write_text(json.dumps(info, ensure_ascii=False))


if a.worker:
    worker()
    sys.exit(0)


# ---------------------------------------------------------------- 부모(감독)
def elapsed():
    return time.perf_counter() - T0


def attempt(tag, matcher, device, deadline, dbg_tmp):
    """자식 프로세스를 deadline(시작 시각 기준 초)까지 실행한다. 성공하면 info dict, 실패하면 None."""
    left = deadline - elapsed()
    if left < 5:
        print(f"[run_s2] {tag}: 남은 시간 {left:.0f}s 부족, 건너뜀", file=sys.stderr)
        return None, 0
    dbg_tmp.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--images", a.images, "--out", a.out, "--debug", str(dbg_tmp),
           "--worker", matcher] + (["--no_place"] if a.no_place else [])
    env = dict(os.environ, ERP_DEVICE=device)
    try:
        p = subprocess.run(cmd, env=env, timeout=left, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.TimeoutExpired as e:
        print(f"[run_s2] {tag}: 시간 초과({left:.0f}s) -> 강등", file=sys.stderr)
        return None, -1
    sys.stderr.write(p.stderr[-3000:])
    if p.returncode != 0 or not dbg_tmp.exists():
        print(f"[run_s2] {tag}: 실패 rc={p.returncode} -> 강등", file=sys.stderr)
        return None, p.returncode
    try:
        return json.loads(dbg_tmp.read_text()), 0
    except Exception:
        return None, 1


def _gray_png(w, h, v=128):
    import struct
    import zlib

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = (b"\x00" + bytes([v]) * (3 * w)) * h
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def main():
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = out.with_name(out.stem + ".ph.png")
        tmp.write_bytes(_gray_png(2048, 1024))  # 0) 플레이스홀더(표준 라이브러리만 사용: 부모의 시작 비용을 줄인다)
        os.replace(tmp, out)
    except Exception:
        traceback.print_exc()
    dbg_tmp = out.with_name(out.stem + ".child.json")
    device = "cuda"
    stages = [(a.matcher, a.matcher, DEADLINE[a.matcher])] + ([("sift", "sift", DEADLINE["sift"])] if a.matcher != "sift" else [])
    info, used, trail, cuda_retry = None, None, [], 1
    while stages:
        tag, matcher, dl = stages[0]
        info, rc = attempt(tag, matcher, device, dl, dbg_tmp)
        trail.append({"stage": tag, "dev": device, "ok": info is not None, "rc": rc, "t": round(elapsed(), 1)})
        if info is not None:
            used = tag
            break
        if rc == 3 and device == "cuda":  # CUDA 초기화 실패: 한 번 재시도, 그래도 안 되면 CPU(SIFT)
            if cuda_retry > 0:
                cuda_retry -= 1
                time.sleep(2)
                continue
            device = "cpu"
            stages = [("sift_cpu", "sift", DEADLINE["sift_cpu"])]
            print("[run_s2] CUDA 사용 불가 -> CPU(SIFT) 경로", file=sys.stderr)
            continue
        stages.pop(0)
    if info is None:
        info, rc = attempt("nominal", "nominal", device, DEADLINE["nominal"], dbg_tmp)
        if info is None and device == "cuda" and rc == 3:
            device = "cpu"
            info, rc = attempt("nominal_cpu", "nominal", device, DEADLINE["nominal"], dbg_tmp)
        trail.append({"stage": "nominal", "dev": device, "ok": info is not None, "rc": rc, "t": round(elapsed(), 1)})
        used = "nominal" if info is not None else None
    if info is None:
        print("[run_s2] 모든 단계 실패: 회색 플레이스홀더 PNG 를 유지합니다", file=sys.stderr)
        info = {"registered": 0, "total_sec": round(elapsed(), 2), "timing": {}, "hfov_est": None}
    info.update({"matcher": used, "device": device, "fallback_trail": trail, "wall_sec": round(elapsed(), 2)})
    dbg_tmp.unlink(missing_ok=True)
    print(json.dumps({"matcher": used, "device": device, **{k: info.get(k) for k in ("registered", "hfov_est", "total_sec", "timing")}},
                     ensure_ascii=False))
    if a.debug:
        try:
            Path(a.debug).write_text(json.dumps(info, indent=1, ensure_ascii=False))
        except Exception:
            traceback.print_exc()


try:
    main()
except Exception:
    traceback.print_exc()  # 어떤 경우에도 종료 코드 0 과 (최소) 플레이스홀더 PNG 를 남긴다
sys.exit(0)
