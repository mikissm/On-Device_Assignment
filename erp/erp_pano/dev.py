"""연산 장치 선택. run_s2.py 가 CUDA 점검 결과에 따라 ERP_DEVICE 환경변수로 지정한다(기본 cuda)."""
import os


def dev():
    return os.environ.get("ERP_DEVICE", "cuda")
