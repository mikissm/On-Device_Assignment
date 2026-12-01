"""공식 run_eval.py의 세트별 점수와 평가 평균을 표시한다."""
import argparse
import json
import math
import re
import sys
from pathlib import Path


def number(record, key, location):
    value = record.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{location}의 {key} 값이 없거나 유효한 숫자가 아닙니다")
    return value


def expected_ids(directory, only):
    selected = set(only or [])
    if directory is None:
        return selected or None
    available = {p.name for p in directory.iterdir() if (p / "public/images").is_dir()}
    if not available:
        raise ValueError(f"평가할 세트가 없습니다: {directory}")
    if selected - available:
        raise ValueError(f"입력 폴더에서 찾을 수 없는 세트: {', '.join(sorted(selected - available))}")
    return selected or available


def read_summary(path, expected):
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not isinstance(summary.get("sets"), list) or not summary["sets"]:
        raise ValueError("공식 세트별 결과 목록(sets)이 없거나 비었습니다")
    seen = set()
    for row in summary["sets"]:
        if not isinstance(row, dict) or not isinstance(row.get("set"), str) or not row["set"]:
            raise ValueError("세트 ID가 없거나 유효하지 않습니다")
        sid = row["set"]
        if sid in seen:
            raise ValueError(f"세트 ID 중복: {sid}")
        seen.add(sid)
        number(row, "seconds", sid)
        score = number(row, "score", sid)
        status = row.get("status")
        if status == "ok":
            for key in ("psnr", "lpips", "tilt_deg"):
                number(row, key, sid)
        elif status in ("timeout", "no_output") or (isinstance(status, str) and re.fullmatch(r"error\(-?\d+\)", status)):
            if score != 0:
                raise ValueError(f"{sid}의 {status} 결과에 0점이 아닌 점수가 기록됐습니다")
        else:
            raise ValueError(f"{sid}의 status 값이 유효하지 않습니다: {status!r}")
    if expected is not None and seen != expected:
        missing = ", ".join(sorted(expected - seen)) or "없음"
        extra = ", ".join(sorted(seen - expected)) or "없음"
        raise ValueError(f"평가 세트 불일치 (누락 {missing}, 추가 {extra})")
    number(summary, "mean_quality", "평균")
    number(summary, "mean_seconds", "평균")
    return summary


def select_summary(result, expected, runs):
    if result is not None:
        path = result / "summary.json" if result.is_dir() else result
        try:
            return path, read_summary(path, expected)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    candidates = sorted(runs.glob("*/summary.json"), key=lambda p: (p.stat().st_mtime_ns, p), reverse=True)
    if not candidates:
        raise ValueError(f"{runs} 아래에 공식 평가 결과(summary.json)가 없습니다")
    latest_error = None
    for path in candidates:
        try:
            return path, read_summary(path, expected)
        except (OSError, ValueError) as exc:
            if latest_error is None:
                latest_error = f"{path}: {exc}"
    raise ValueError(f"완료된 공식 평가를 찾지 못했습니다. 최근 결과: {latest_error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", nargs="?", type=Path, help="결과 폴더 또는 summary.json (기본값: 최근 완료된 공식 평가)")
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "official",
                        help="완료된 평가를 검색할 상위 폴더")
    parser.add_argument("--sets-dir", type=Path, help="입력 세트 폴더와 결과의 세트 ID를 대조")
    parser.add_argument("--only", nargs="+", metavar="ID", help="결과에 포함되어야 하는 세트 ID")
    args = parser.parse_args()
    try:
        path, summary = select_summary(args.result, expected_ids(args.sets_dir, args.only), args.runs_dir)
    except (OSError, ValueError) as exc:
        print(f"공식 평가 요약 오류: {exc}", file=sys.stderr)
        return 1

    rows = summary["sets"]
    width = max(len("set"), *(len(row["set"]) for row in rows))
    print(path)
    print(f"{'set':<{width}}  {'status':<12}  {'score':>7}  {'seconds':>8}")
    for row in rows:
        print(f"{row['set']:<{width}}  {row['status']:<12}  {row['score']:7.2f}  {row['seconds']:8.2f}")
    # run_eval.py counts the full time limit for failed sets in mean_seconds.
    print(f"{len(rows)}세트  평균 품질 {summary['mean_quality']:.2f}점  평균 시간 {summary['mean_seconds']:.2f}초")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
