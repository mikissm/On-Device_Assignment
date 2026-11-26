"""포즈(카메라→세계 회전)와 화각이 주어졌을 때 ERP 를 합성한다 (GPU grid_sample, 페더 블렌딩).

좌표 규약은 common.py 와 같다: 카메라 x=오른쪽, y=위, z=광축, 픽셀 v 는 아래로 증가.
ERP 방향 d(세계) → 카메라 좌표 dc = d @ R (R = cam2world).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .dev import dev
from .geom import erp_dirs, intrinsics


def vignette_map(w, h, k=0.18):
    """make_set.py 의 비네팅 모델 (보정은 이 값으로 나눈다)."""
    xs, ys = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h) * h / w)
    return (1.0 - k * (xs ** 2 + ys ** 2)).astype(np.float32)


def _project(dirs, R, f, cx, cy, w, h):
    """dirs (N,3) 세계 방향 → 이미지 좌표 (x,y) 와 유효 마스크."""
    dc = dirs @ R
    z = dc[:, 2].clamp(min=1e-6)
    x = f * dc[:, 0] / z + cx
    y = cy - f * dc[:, 1] / z
    valid = (dc[:, 2] > 1e-3) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return x, y, valid


def feather_weight(x, y, w, h, power=2.0):
    """가장자리에서 0, 중심에서 1 로 가는 가중치."""
    wx = torch.minimum(x, (w - 1) - x) / ((w - 1) / 2)
    wy = torch.minimum(y, (h - 1) - y) / ((h - 1) / 2)
    return (torch.minimum(wx, wy).clamp(min=0) ** power)


@torch.inference_mode()
def render_erp(images, Rs, hfov_deg, out_w=2048, gains=None, vignette_k=0.18,
               device=None, return_parts=False, feather_power=2.0):
    """images: BGR uint8 (h,w,3) 리스트. Rs: (n,3,3) cam2world. gains: (n,3) BGR 이득(나눔).
    반환: BGR uint8 (H,W,3). 어떤 사진도 안 덮인 픽셀은 0."""
    device = device or dev()
    out_h = out_w // 2
    h, w = images[0].shape[:2]
    f, cx, cy = intrinsics(w, h, hfov_deg)
    dirs = torch.from_numpy(erp_dirs(out_w, out_h).reshape(-1, 3).astype(np.float32)).to(device)
    vig = torch.from_numpy(vignette_map(w, h, vignette_k)).to(device) if vignette_k else None
    acc = torch.zeros(out_h * out_w, 3, device=device)
    wsum = torch.zeros(out_h * out_w, 1, device=device)
    for i, (img, R) in enumerate(zip(images, Rs)):
        t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)  # 3,h,w (BGR)
        if vig is not None:
            t = t / vig[None]
        if gains is not None:
            t = t / torch.as_tensor(np.ascontiguousarray(gains[i]), dtype=torch.float32, device=device)[:, None, None]
        Rt = torch.as_tensor(np.asarray(R), dtype=torch.float32, device=device)
        x, y, valid = _project(dirs, Rt, f, cx, cy, w, h)
        idx = valid.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        xv, yv = x[idx], y[idx]
        grid = torch.stack([xv / (w - 1) * 2 - 1, yv / (h - 1) * 2 - 1], -1)[None, None]
        samp = F.grid_sample(t[None], grid, mode="bilinear", padding_mode="border", align_corners=True)
        samp = samp[0, :, 0, :].T  # n,3
        wt = feather_weight(xv, yv, w, h, feather_power)[:, None] + 1e-4
        acc[idx] += samp * wt
        wsum[idx] += wt
    out = acc / wsum.clamp(min=1e-8)
    out[wsum[:, 0] < 1e-8] = 0
    out = (out.clamp(0, 1) * 255 + 0.5).to(torch.uint8).reshape(out_h, out_w, 3).cpu().numpy()
    if return_parts:
        return out, (wsum.reshape(out_h, out_w).cpu().numpy())
    return out


@torch.inference_mode()
def estimate_gains(images, Rs, hfov_deg, vignette_k=0.18, w_small=512, device=None, min_overlap=500):
    """겹침 영역의 채널별 평균 로그 비로 사진별 이득(BGR)을 최소제곱으로 푼다. 평균 로그 이득 = 0 으로 고정."""
    device = device or dev()
    out_h = w_small // 2
    h, w = images[0].shape[:2]
    f, cx, cy = intrinsics(w, h, hfov_deg)
    dirs = torch.from_numpy(erp_dirs(w_small, out_h).reshape(-1, 3).astype(np.float32)).to(device)
    vig = torch.from_numpy(vignette_map(w, h, vignette_k)).to(device) if vignette_k else None
    n = len(images)
    vals = torch.full((n, out_h * w_small, 3), float("nan"), device=device)
    for i, (img, R) in enumerate(zip(images, Rs)):
        t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        if vig is not None:
            t = t / vig[None]
        Rt = torch.as_tensor(np.asarray(R), dtype=torch.float32, device=device)
        x, y, valid = _project(dirs, Rt, f, cx, cy, w, h)
        # 가장자리 근처는 제외 (보간·비네팅 오차)
        valid &= feather_weight(x, y, w, h, 1.0) > 0.15
        idx = valid.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        grid = torch.stack([x[idx] / (w - 1) * 2 - 1, y[idx] / (h - 1) * 2 - 1], -1)[None, None]
        s = F.grid_sample(t[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
        vals[i, idx] = s
    vals = vals.cpu().numpy()
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            ok = ~np.isnan(vals[i, :, 0]) & ~np.isnan(vals[j, :, 0])
            vi, vj = vals[i][ok], vals[j][ok]
            good = (vi.min(1) > 0.04) & (vj.min(1) > 0.04) & (vi.max(1) < 0.97) & (vj.max(1) < 0.97)
            if good.sum() < min_overlap:
                continue
            r = np.log(vi[good].mean(0)) - np.log(vj[good].mean(0))  # 3
            row = np.zeros(n); row[i], row[j] = 1, -1
            rows.append(row); rhs.append(r)
    if not rows:
        return np.ones((n, 3))
    A = np.vstack(rows + [np.ones(n) * 10.0])  # 평균 0 제약
    B = np.vstack(rhs + [np.zeros(3)])
    sol, *_ = np.linalg.lstsq(A, B, rcond=None)
    return np.exp(sol)
