"""검증용 실내 파노라마(ERP) 내려받기: Poly Haven 실내 HDRI (라이선스 CC0, 출처 표기 불필요).

- 스튜디오·실외 카테고리는 제외하고 이름순으로 N 개 간격 추출한다.
- 4k .hdr 를 받아 MD5 를 검증하고, 노출 정규화 + 톤맵핑 + 감마로 8비트 JPG(4096x2048)로 변환한다.
- 결과: erp/data_ext/panos/<id>.jpg 와 manifest.json (원본 URL·MD5·라이선스). data_ext/ 는 저장소에 올리지 않는다.
사용: python tools/fetch_validation_panos.py --count 40 --step 5
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
UA = {"User-Agent": "erp-validation-script/1.0"}
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_ext" / "panos"
API = "https://api.polyhaven.com"


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)


def tonemap(hdr):
    hdr = np.nan_to_num(hdr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    lum = hdr.mean(2)
    s = 0.35 / max(float(np.median(lum[lum > 0])) if (lum > 0).any() else 1.0, 1e-6)
    v = hdr * s
    white = 4.0
    v = v * (1 + v / white ** 2) / (1 + v)           # 확장 Reinhard
    v = np.clip(v, 0, 1) ** (1 / 2.2)
    return (v * 255 + 0.5).astype(np.uint8)


ap = argparse.ArgumentParser()
ap.add_argument("--count", type=int, default=40)
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--res", default="4k")
ap.add_argument("--ids", default=None, help="쉼표로 구분한 에셋 이름을 직접 지정(지정하면 --count/--step 은 무시)")
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
assets = json.load(get(f"{API}/assets?t=hdris&c=indoor"))
cand = sorted(k for k, v in assets.items()
              if "indoor" in v["categories"] and "outdoor" not in v["categories"] and "studio" not in v["categories"])
pick = [k.strip() for k in a.ids.split(",")] if a.ids else cand[::a.step][:a.count]
bad_ids = [k for k in pick if k not in assets]
if bad_ids:
    raise SystemExit(f"없는 에셋: {bad_ids}")
print(f"후보 {len(cand)}개 중 {len(pick)}개 선택", flush=True)
MF = OUT.parent / "manifest.json"
manifest = json.loads(MF.read_text()) if MF.exists() else {"source": "https://polyhaven.com/hdris", "license": "CC0", "items": {}}  # 기존 항목은 보존한다
for k in pick:
    jpg = OUT / f"{k}.jpg"
    if jpg.exists():
        manifest["items"][k] = {"status": "cached"}; continue
    try:
        f = json.load(get(f"{API}/files/{k}"))
        h = f["hdri"][a.res]["hdr"]
        tmp = OUT / f"{k}.hdr"
        t0 = time.time()
        with get(h["url"], timeout=300) as r, open(tmp, "wb") as w:
            md5 = hashlib.md5()
            while chunk := r.read(1 << 20):
                w.write(chunk); md5.update(chunk)
        if md5.hexdigest() != h["md5"]:
            raise IOError(f"MD5 불일치 {md5.hexdigest()} != {h['md5']}")
        img = cv2.imread(str(tmp), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError("HDR 디코딩 실패")
        img = img[..., :3][..., ::-1] if img.ndim == 3 else img  # RGB 순서로 계산 후 아래서 BGR 저장
        ldr = tonemap(img)[..., ::-1]
        if ldr.shape[:2] != (2048, 4096):
            ldr = cv2.resize(ldr, (4096, 2048), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(jpg), ldr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        tmp.unlink()
        manifest["items"][k] = {"url": h["url"], "md5": h["md5"], "mb": round(h["size"] / 1e6, 1), "sec": round(time.time() - t0, 1)}
        print(f"OK {k} {manifest['items'][k]['mb']}MB {manifest['items'][k]['sec']}s", flush=True)
    except Exception as e:
        manifest["items"][k] = {"error": repr(e)}
        print(f"FAIL {k}: {e!r}", flush=True)
MF.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print("완료:", sum(1 for v in manifest["items"].values() if "error" not in v), "/", len(pick))
