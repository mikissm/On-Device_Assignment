"""공식 score.py 와 동일한 결과를 더 빨리 내는 래퍼 (개발용). 원본 파일은 수정하지 않는다.

병목: common.erp_dirs(W, H) 를 회전 탐색마다 수천 번 재계산한다(입력이 같으므로 결과도 같다).
이 래퍼는 erp_dirs 를 (W,H) 기준으로 캐시한 뒤 원본 score.py 를 그대로 실행한다.
캐시된 배열은 호출 측에서 변경하지 않는다(rotate_erp 는 `@ R.T` 로 새 배열을 만든다).
공식 제출 평가는 원본 score.py 를 사용한다.
사용: python score_fast.py --set <set> --pred <png> [--json out.json]
"""
import functools
import runpy
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "Jetson ERP"
sys.path.insert(0, str(DATA))
import common  # noqa: E402

_orig = common.erp_dirs


@functools.lru_cache(maxsize=8)
def _cached(W, H):
    a = _orig(W, H)
    a.setflags(write=False)  # 실수로 변경하면 즉시 오류가 나도록 읽기 전용
    return a


common.erp_dirs = _cached
runpy.run_path(str(DATA / "score.py"), run_name="__main__")
