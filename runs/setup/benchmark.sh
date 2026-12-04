set -eu
while ! test -f runs/setup/models.rc; do sleep 3; done
test "$(cat runs/setup/models.rc)" = 0
python -u - <<'PY'
from pathlib import Path
import datetime, json, statistics as st, struct, subprocess, time
root = Path("runs") / ("team4-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
root.mkdir()
Path("runs/setup/benchmark.path").write_text(str(root)+"\n")
print(root)
rows = []
for images in sorted(Path("data/Jetson ERP/sets").glob("t*/public/images")):
    sid = images.parents[1].name
    assert len(list(images.glob("*.jpg"))) == 24, sid
    png, dbg = root / (sid+".png"), root / (sid+".debug.json")
    with (root/(sid+".run.log")).open("w") as log:
        start = time.perf_counter()
        p = subprocess.run(["make","run","SET="+sid,"OUT="+str(png),"DEBUG="+str(dbg)],stdout=log,stderr=subprocess.STDOUT,timeout=305)
        seconds = time.perf_counter() - start
        p.check_returncode()
    with png.open("rb") as f:
        header = f.read(29)
    assert header[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">IIBB",header[16:26]) == (2048,1024,8,2), sid
    info=json.loads(dbg.read_text())
    row={"set":sid, "make_run_seconds":round(seconds,3), "matcher":info.get("matcher"), "backend":info.get("backend"),"device":info.get("device")}
    rows.append(row)
    (root/"timings.json").write_text(json.dumps(rows,indent=2))
    print("RUN",row,flush=True)
assert len(rows) == 10
for row in rows:
    sid = row["set"]
    png, js = root/(sid+".png"), root/(sid+".score.json")
    with (root/(sid+".score.log")).open("w") as log:
        subprocess.run(["make","score","SET="+sid,"OUT="+str(png),"SCORE_JSON="+str(js)],stdout=log,stderr=subprocess.STDOUT,check=True)
    score=json.loads(js.read_text())
    row.update({k:score[k] for k in ("score","psnr","lpips","tilt_deg","passed")})
    print("SCORE",sid,row["score"],flush=True)
    (root/"scored.json").write_text(json.dumps(rows,indent=2))
means={key:round(st.mean(r[key] for r in rows),5) for key in ("make_run_seconds","score","psnr","lpips")}
report={"means":means,"sets":rows}
(root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
print("MEANS",means)
PY