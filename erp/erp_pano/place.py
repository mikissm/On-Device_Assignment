"""S4a: 매칭으로 등록하지 못한 사진을 남은 슬롯 후보 + 광도 정렬로 배치한다.

제출 경로 모듈(hidden/ 미사용).
배치 순서: 등록된 사진으로 저해상도 ERP 를 합성 → (미등록 사진 × 남은 슬롯) 마다 공칭 포즈 근방에서
합성 ERP 와의 정규화 상호상관(NCC)이 최대인 회전을 탐색 → 헝가리안으로 사진-슬롯 일대일 배정.
무늬가 없어 NCC 가 정보를 주지 못하면 공칭 포즈(prior)를 그대로 쓴다.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.transform import Rotation as Rot

from .dev import dev
from .geom import erp_dirs, intrinsics
from .pipeline import slot_poses, POLAR
from .render import render_erp, vignette_map, _project

DOWN = 3          # 사진 축소 배율 (864x648 → 288x216)
ERP_W = 1024      # 비교용 저해상도 ERP 폭
MIN_OVERLAP = 2500
PRIOR_W = 1.0     # 공칭 포즈 이탈 패널티 (rad² 당)
HP_ERP = 14.0     # 고역 통과 시그마(ERP 화소). 조명·음영 같은 저주파 상관이 NCC 를 지배하는 것을 막는다
HP_IMG = 19.0     # 같은 각도 크기의 사진 쪽 시그마 (사진 해상도가 ERP 보다 약 1.4배 조밀)
HP = True


def _small(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (w // DOWN, h // DOWN), interpolation=cv2.INTER_AREA)


class Placer:
    def __init__(self, imgs_reg, Rs_reg, hfov, device=None):
        device = device or dev()
        self.dev = device
        self.hfov = hfov
        comp, wsum = render_erp([_small(i) for i in imgs_reg], Rs_reg, hfov, out_w=ERP_W, return_parts=True)
        g = cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        self.comp = torch.from_numpy(g).to(device)
        m = (wsum > 0.05).astype(np.float32)
        if HP:  # 마스크 경계 영향을 줄이기 위해 정규화 블러를 뺀다
            bl = cv2.GaussianBlur(g * m, (0, 0), HP_ERP) / np.maximum(cv2.GaussianBlur(m, (0, 0), HP_ERP), 1e-3)
            g = (g - bl) * m
            self.comp = torch.from_numpy(g).to(device)
        self.mask = torch.from_numpy(m > 0).to(device)
        H, W = g.shape
        self.dirs = torch.from_numpy(erp_dirs(W, H).reshape(-1, 3).astype(np.float32)).to(device)
        self.shape = (H, W)

    def prep(self, img):
        s = _small(img)
        h, w = s.shape[:2]
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        g = g / vignette_map(w, h)  # 비네팅 보정
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        if HP:
            g = g - cv2.GaussianBlur(g, (0, 0), HP_IMG)
        return torch.from_numpy(g)[None, None].to(self.dev), (w, h)

    @torch.inference_mode()
    def ncc_cost(self, gray_t, wh, R, R_nom, polar=False):
        w, h = wh
        f, cx, cy = intrinsics(w, h, self.hfov)
        Rt = torch.as_tensor(R, dtype=torch.float32, device=self.dev)
        x, y, valid = _project(self.dirs, Rt, f, cx, cy, w, h)
        idx = valid.nonzero(as_tuple=True)[0]
        if polar:  # 극점(천장/바닥) 슬롯: 광축 둘레 회전(yaw)은 원래 자유 → 광축 방향(기울기)에만 벌점
            ang = float(np.arccos(np.clip(R_nom[:, 2] @ R[:, 2], -1.0, 1.0)))
        else:
            ang = float(np.linalg.norm(Rot.from_matrix(R_nom.T @ R).as_rotvec()))
        prior = PRIOR_W * ang ** 2
        if idx.numel() == 0:
            return 1.0 + prior
        flat_mask = self.mask.reshape(-1)
        sel = flat_mask[idx]
        idx = idx[sel]
        if idx.numel() < MIN_OVERLAP:
            return 1.0 + prior
        xv, yv = x[valid][sel], y[valid][sel]
        grid = torch.stack([xv / (w - 1) * 2 - 1, yv / (h - 1) * 2 - 1], -1)[None, None]
        a = F.grid_sample(gray_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
        b = self.comp.reshape(-1)[idx]
        a = a - a.mean(); b = b - b.mean()
        sa, sb = a.std(), b.std()
        if sa < (0.002 if HP else 0.006) or sb < (0.002 if HP else 0.006):
            return 0.9 + prior  # 무늬가 없어 비교 불가
        ncc = float((a * b).mean() / (sa * sb + 1e-8))
        return 1.0 - ncc + prior

    def search(self, img_prep, R_nom, polar):
        gray_t, wh = img_prep

        def pose(p):
            if polar:  # p = (yaw 회전 φ, 기울기 두 축) : 광축 둘레 회전 + 작은 기울기
                return R_nom @ Rot.from_euler("zxy", [p[0], p[1], p[2]]).as_matrix()
            return R_nom @ Rot.from_rotvec(p).as_matrix()

        cost = lambda p: self.ncc_cost(gray_t, wh, pose(p), R_nom, polar)
        best = (np.inf, None)
        if polar:
            cands = [(np.radians(phi), np.radians(a), np.radians(b))
                     for phi in range(0, 360, 12) for a in (-5, 0, 5) for b in (-5, 0, 5)]
        else:
            g = np.radians([-6.0, -3.0, 0.0, 3.0, 6.0])
            cands = [(a, b, c) for a in g for b in g for c in g]
        for p in cands:
            c = cost(np.array(p))
            if c < best[0]:
                best = (c, np.array(p))
        res = minimize(cost, best[1], method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 120,
                                "initial_simplex": best[1] + np.vstack([np.zeros(3), np.eye(3) * 0.03])})
        if res.fun < best[0]:
            best = (res.fun, res.x)
        return best[0], pose(best[1])


def place_unregistered(imgs, names, reg, Rw, asg, hfov, log=print):
    """reg: 등록 사진 인덱스, Rw: {i: 세계 회전}, asg: {i: 슬롯}. 반환: (추가된 {i: R}, 추가 슬롯 {i: t}, 정보)."""
    n = len(imgs)
    unreg = [i for i in range(n) if i not in reg]
    used = set(asg[i] for i in reg)
    slots_left = [t for t in range(24) if t not in used]
    if not unreg or not slots_left:
        return {}, {}, {"placed": []}
    slotR, _ = slot_poses()
    P = Placer([imgs[i] for i in reg], [Rw[i] for i in reg], hfov)
    cost = np.full((len(unreg), len(slots_left)), 9.0)
    poses = {}
    for a, i in enumerate(unreg):
        prep = P.prep(imgs[i])
        for b, t in enumerate(slots_left):
            c, R = P.search(prep, slotR[t], t in POLAR)
            cost[a, b] = c
            poses[(i, t)] = R
    r, c = linear_sum_assignment(cost)
    add, add_slot, info = {}, {}, []
    for a, b in zip(r, c):
        i, t = unreg[a], slots_left[b]
        add[i] = poses[(i, t)]
        add_slot[i] = t
        info.append({"image": names[i], "slot": int(t), "cost": round(float(cost[a, b]), 4)})
    return add, add_slot, {"placed": info}
