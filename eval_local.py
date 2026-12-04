"""공식 run_eval.py 와 같은 방식으로 시간·점수를 재는 로컬용 스크립트 (sudo 없음).

공식과 같은 점: 세트마다 명령 1회 실행, 시간 = 명령 시작~종료 wall clock, 세트당 300초 제한,
  종료 코드 0 이어도 PNG 가 없으면 no_output(0점), 채점은 data/Jetson ERP/score.py.
다른 점: 같은 계정의 새 프로세스를 전부 죽이지 않고, 띄운 명령의 프로세스 그룹만 정리한다.

사용: python eval_local.py [--only t01 t02] [--out runs/내폴더] [--no-score]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--sets", default=os.path.join(ROOT, "data/Jetson ERP/sets"))
ap.add_argument("--out", default=os.path.join(ROOT, "runs", "local-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
ap.add_argument("--runner", default=os.path.join(ROOT, "build/run_s2"))
ap.add_argument("--models", default=os.path.join(ROOT, "models"))
ap.add_argument("--limit", type=float, default=300.0)
ap.add_argument("--only", nargs="*", default=None)
ap.add_argument("--no-score", action="store_true")
ap.add_argument("--inherit-env", action="store_true", help="환경 초기화 없이 현재 터미널 환경을 그대로 쓴다")
a = ap.parse_args()

official = os.path.join(ROOT, "data/Jetson ERP")
import pwd
extra = {"ERP_MODEL_DIR": os.path.abspath(a.models), "PYTHONDONTWRITEBYTECODE": "1",
         "TORCH_HOME": os.path.join(os.path.abspath(a.models), "torch_home")}
if a.inherit_env:
    env = dict(os.environ, **extra)
else:  # 공식 make eval 의 `setpriv --reset-env` 와 같은 깨끗한 환경
    pw = pwd.getpwuid(os.getuid())
    env = {"HOME": pw.pw_dir, "SHELL": pw.pw_shell, "USER": pw.pw_name, "LOGNAME": pw.pw_name,
           "PATH": "/usr/local/bin:/usr/bin:/bin", **extra}
    if "TERM" in os.environ:
        env["TERM"] = os.environ["TERM"]
os.makedirs(a.out, exist_ok=True)
ids = sorted(d for d in os.listdir(a.sets) if os.path.isdir(os.path.join(a.sets, d, "public", "images")))
if a.only:
    ids = [i for i in ids if i in a.only]
if not ids:
    sys.exit(f"public/images 가 있는 세트가 없습니다: {a.sets}")
print("결과 폴더:", a.out, flush=True)

rows = []
for sid in ids:
    public = os.path.join(a.sets, sid, "public")
    out_png = os.path.abspath(os.path.join(a.out, f"{sid}.png"))
    if os.path.exists(out_png):
        os.remove(out_png)
    cmd = [a.runner, "--images", os.path.join(public, "images"), "--out", out_png]
    log = open(os.path.join(a.out, f"{sid}.log"), "w")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        rc = proc.wait(timeout=a.limit)
        status = "ok" if rc == 0 else f"error({rc})"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        status = "timeout"
    sec = time.perf_counter() - t0
    log.close()
    try:  # 이 명령이 남긴 하위 프로세스만 정리 (다른 터미널은 건드리지 않는다)
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    if status == "ok" and not os.path.exists(out_png):
        status = "no_output"
    row = {"set": sid, "seconds": round(sec, 2), "status": status}
    if not a.no_score and status == "ok" and os.path.isdir(os.path.join(a.sets, sid, "hidden")):
        js = os.path.join(a.out, f"{sid}.json")
        subprocess.run([sys.executable, os.path.join(official, "score.py"), "--set", os.path.join(a.sets, sid),
                        "--pred", out_png, "--json", js], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        if os.path.exists(js):
            r = json.load(open(js))
            row.update({k: r[k] for k in ("psnr", "lpips", "tilt_deg", "score")})
    if status != "ok":
        row["score"] = 0.0
    rows.append(row)
    print(f"{sid}  {status:10s}  {sec:7.1f} s" + (f"  quality {row['score']:.2f}" if "score" in row else ""), flush=True)

ok_t = [r["seconds"] if r["status"] == "ok" else a.limit for r in rows]
summary = {"cmd": " ".join(["ERP_MODEL_DIR=" + env["ERP_MODEL_DIR"], a.runner, "--images {images} --out {out}"]),
           "limit_s": a.limit, "mean_seconds": round(sum(ok_t) / len(ok_t), 2), "sets": rows}
if all("score" in r for r in rows):
    summary["mean_quality"] = round(sum(r["score"] for r in rows) / len(rows), 3)
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, ensure_ascii=False)
print(f"평균 시간 {summary['mean_seconds']} s" + (f", 평균 품질 {summary['mean_quality']}" if "mean_quality" in summary else ""))
