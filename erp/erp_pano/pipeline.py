"""S2 파이프라인: 사진 24장만으로 포즈·화각을 추정해 ERP 를 합성한다 (SIFT 기반).

제출 경로 모듈이므로 hidden/ 을 절대 읽지 않는다. 입력은 이미지 폴더뿐이다.

흐름
  1 특징 추출(RootSIFT)  2 쌍별 매칭(GPU, 비율+상호)  3 쌍별 순수 회전 RANSAC, 화각 격자 탐색
  4 최대 신장 트리로 회전 초기화  5 촬영 패턴 슬롯 배정 + 중력(전역 회전 G) 추정
  6 번들 조정(회전 + 공통 화각, 슬롯 prior)  7 패턴 Procrustes 로 수평 재정렬  8 합성
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation as Rot

from .dev import dev
from .geom import capture_plan, pose_to_R, intrinsics
from .render import render_erp, estimate_gains

FINAL_FEATHER_POWER = 0.7  # 최종 렌더의 페더 지수. 10세트 실측: 0.7 은 모든 세트에서 개선(최소 +0.25), 평균 +0.54. 배치용 합성은 기본 2.0 유지.
LG_WORKERS = int(os.environ.get("ERP_LG_WORKERS", "3"))  # LightGlue 동시 실행 수(1 이면 순차)
COARSE_CAP = int(os.environ.get("ERP_COARSE_CAP", "100"))  # 0 이면 상한 없음
COARSE_PAIRS = int(os.environ.get("ERP_COARSE_PAIRS", "60"))  # 0 이면 끔(전체 쌍 × 화각 6개)
POLAR = {22, 23}  # capture_plan 인덱스: 22 천장(pitch +90), 23 바닥(pitch -90)


def save_png_atomic(path, img):
    """임시 파일에 쓰고 디코딩·크기를 검증한 뒤 교체한다(저장 실패를 성공으로 오인하지 않기 위해)."""
    import os
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), img):
        raise IOError(f"PNG 저장 실패: {tmp}")
    chk = cv2.imread(str(tmp), cv2.IMREAD_COLOR)
    if chk is None or chk.shape != img.shape:
        raise IOError(f"PNG 검증 실패: {tmp}")
    os.replace(tmp, path)


# ------------------------------------------------------------------ 입력·특징
def load_images(images_dir):
    paths = sorted(Path(images_dir).glob("*.jpg"))
    imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    assert all(i is not None for i in imgs) and len(imgs) > 0
    return [p.name for p in paths], imgs


def extract_sift(imgs, nfeatures=4000, contrast=0.02):
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast)
    kps, descs = [], []
    for im in imgs:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        kp, d = sift.detectAndCompute(g, None)
        if d is None or len(kp) == 0:
            kps.append(np.zeros((0, 2), np.float32)); descs.append(np.zeros((0, 128), np.float32)); continue
        d = d / (np.abs(d).sum(1, keepdims=True) + 1e-8)  # RootSIFT
        d = np.sqrt(d).astype(np.float32)
        kps.append(np.array([k.pt for k in kp], np.float32)); descs.append(d)
    return kps, descs


@torch.inference_mode()
def match_all(descs, min_raw=12, ratio=0.8, device=None):
    """모든 쌍에 대해 (비율검사 + 상호 최근접) 매칭. 반환: {(i,j): (idx_i, idx_j)}"""
    device = device or dev()
    D = [torch.from_numpy(d).to(device) for d in descs]
    out = {}
    n = len(D)
    for i in range(n):
        for j in range(i + 1, n):
            if len(D[i]) < 8 or len(D[j]) < 8:
                continue
            dist = torch.cdist(D[i], D[j])
            v, ix = dist.topk(2, dim=1, largest=False)
            ok = v[:, 0] < ratio * v[:, 1]
            back = dist.argmin(0)
            qi = torch.arange(len(D[i]), device=device)
            mutual = back[ix[:, 0]] == qi
            sel = ok & mutual
            if int(sel.sum()) >= min_raw:
                out[(i, j)] = (qi[sel].cpu().numpy(), ix[sel, 0].cpu().numpy())
    return out


# ------------------------------------------------------------------ SuperPoint + LightGlue (S3)
@torch.inference_mode()
def extract_superpoint(imgs, max_kp=2048, device=None):
    device = device or dev()
    from lightglue import SuperPoint
    from lightglue.utils import numpy_image_to_torch
    ext = SuperPoint(max_num_keypoints=max_kp).eval().to(device)
    kps, feats = [], []
    for im in imgs:
        t = numpy_image_to_torch(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
            f = ext.extract(t)
        feats.append(f)
        kps.append(f["keypoints"][0].float().cpu().numpy())
    return kps, feats


@torch.inference_mode()
def match_lightglue(feats, min_raw=12, device=None, workers=None):
    """모든 쌍 LightGlue 매칭. CUDA 에서는 쌍을 workers 개씩 스레드·CUDA 스트림으로 동시에 돌린다.
    쌍을 하나씩 돌리면 층마다 CPU 동기화 때문에 GPU 가 쉬는데, 동시 실행으로 메운다(Jetson 5세트에서 결과 동일, 2.0~3.5초 단축).
    3개가 가장 빠르고 4개 이상은 이득이 없거나 느려진다."""
    device = device or dev()
    workers = LG_WORKERS if workers is None else workers
    if device != "cuda":
        workers = 1
    from lightglue import LightGlue
    mt = LightGlue(features="superpoint").eval().to(device)
    n = len(feats)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if feats[i]["keypoints"].shape[1] >= 8 and feats[j]["keypoints"].shape[1] >= 8]
    tl = threading.local()

    def one(ij):
        i, j = ij
        with torch.inference_mode():  # 추론 모드와 autocast 는 스레드마다 따로 설정해야 한다
            if device == "cuda":
                if not hasattr(tl, "stream"):
                    tl.stream = torch.cuda.Stream()
                with torch.cuda.stream(tl.stream), torch.autocast(device, dtype=torch.float16):
                    m = mt({"image0": feats[i], "image1": feats[j]})["matches"][0]
                    m = m.cpu().numpy() if len(m) >= min_raw else None  # 스트림 동기화 포함
            else:
                m = mt({"image0": feats[i], "image1": feats[j]})["matches"][0]
                m = m.cpu().numpy() if len(m) >= min_raw else None
        return ij, m

    if workers <= 1:
        res = [one(p) for p in pairs]
    else:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, pairs))
    return {ij: (m[:, 0], m[:, 1]) for ij, m in res if m is not None}


# ------------------------------------------------------------------ 기하
def pix_to_rays(p, f, cx, cy):
    r = np.stack([(p[:, 0] - cx) / f, -(p[:, 1] - cy) / f, np.ones(len(p))], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def kabsch_batch(M):
    """M: (...,3,3) = sum b a^T → b≈R a 인 R."""
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.zeros(M.shape[:-2] + (3, 3)); D[..., 0, 0] = 1; D[..., 1, 1] = 1; D[..., 2, 2] = d
    return U @ D @ Vt


def ransac_rotation(a, b, thr_cos, rng, iters=300):
    n = len(a)
    if n < 6:
        return None, None
    idx = rng.integers(0, n, (iters, 3))
    M = np.einsum("kpi,kpj->kij", b[idx], a[idx])
    R = kabsch_batch(M)
    pred = np.einsum("kij,nj->kni", R, a)
    inl = np.einsum("kni,ni->kn", pred, b) > thr_cos
    k = int(inl.sum(1).argmax())
    mask = inl[k]
    Rb = R[k]
    for _ in range(3):
        if mask.sum() < 4:
            return None, None
        Rb = kabsch_batch(b[mask].T @ a[mask])
        mask = np.einsum("ni,ni->n", a @ Rb.T, b) > thr_cos
    return Rb, mask


def pairwise_rotations(kps, matches, imshape, hfovs, thr_px=3.0, seed=0):
    h, w = imshape
    rng = np.random.default_rng(seed)
    res = {}
    for hf in hfovs:
        f, cx, cy = intrinsics(w, h, hf)
        thr = np.cos(thr_px / f)
        cur = {}
        for (i, j), (qi, qj) in matches.items():
            a = pix_to_rays(kps[i][qi], f, cx, cy)
            b = pix_to_rays(kps[j][qj], f, cx, cy)
            R, mask = ransac_rotation(a, b, thr, rng)
            if R is not None:
                cur[(i, j)] = (R, qi[mask], qj[mask])
        res[hf] = cur
    return res


def edge_ok(key, v, matches, min_inl, min_ratio):
    """간선 채택 조건: RANSAC 인라이어 수와 (인라이어 / 원 매칭) 비율.
    진단 결과 틀린 간선은 비율이 낮다(LightGlue 맞는 간선 중앙 0.9, 틀린 간선 중앙 0.2)."""
    n = len(v[1])
    return n >= min_inl and n >= min_ratio * len(matches[key][0])


def best_hfov(res, matches, min_inl=15, min_ratio=0.0):
    scores = {hf: sum(len(v[1]) for k, v in cur.items() if edge_ok(k, v, matches, min_inl, min_ratio))
              for hf, cur in res.items()}
    hf = max(scores, key=scores.get)
    return hf, scores


def init_rotations(edges, n):
    """edges: {(i,j): (R_ij, ...)} (R_ij: cam i→cam j). 최대 신장 트리로 연결 성분별 초기 회전.
    반환: R[i] (cam→공통 로컬 프레임), 가장 큰 성분의 노드 집합."""
    adj = {i: [] for i in range(n)}
    for (i, j), v in edges.items():
        w = len(v[1])
        adj[i].append((w, j, i, j)); adj[j].append((w, i, i, j))
    seen, comps = set(), []
    R = [None] * n
    for s in sorted(range(n), key=lambda x: -len(adj[x])):
        if s in seen or not adj[s]:
            continue
        R[s] = np.eye(3); seen.add(s); comp = [s]
        frontier = list(adj[s])
        while frontier:
            frontier.sort(key=lambda t: -t[0])  # 가장 강한 간선부터 (Prim)
            w, v, i, j = frontier.pop(0)
            if v in seen:
                continue
            u = j if v == i else i
            Rij = edges[(i, j)][0]
            R[v] = R[u] @ Rij.T if v == j else R[u] @ Rij  # v==j: R_j = R_i R_ij^T / v==i: R_i = R_j R_ij
            seen.add(v); comp.append(v)
            frontier.extend(t for t in adj[v] if t[1] not in seen)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return R, comps


# ------------------------------------------------------------------ 슬롯 배정·중력
def slot_poses():
    plan = capture_plan()
    return [pose_to_R(y, p, 0.0) for (y, p) in plan], plan


def _cost_matrix(G, Rloc, slotR, clip_deg):
    n, S = len(Rloc), len(slotR)
    C = np.zeros((n, S))
    for t in range(S):
        if t in POLAR:
            ax = np.array([0, 0, 1.0])
            for i in range(n):
                C[i, t] = np.degrees(np.arccos(np.clip((G @ Rloc[i] @ ax) @ (slotR[t] @ ax), -1, 1)))
        else:
            for i in range(n):
                C[i, t] = np.degrees(np.linalg.norm(Rot.from_matrix(slotR[t].T @ G @ Rloc[i]).as_rotvec()))
    return np.minimum(C, clip_deg), C


def assign_slots(Rloc, comp, clip_deg=15.0, topk=None):
    """연결 성분 comp 의 사진을 24 슬롯에 배정하고 전역 회전 G(로컬→세계)를 찾는다.
    가설: (앵커 사진 a, 슬롯 t) → G = P_t R_a^T, 이후 헝가리안 배정 비용 합이 최소인 가설을 선택."""
    slotR, plan = slot_poses()
    nodes = list(comp)
    Rl = [Rloc[i] for i in nodes]
    best = (np.inf, None, None)
    # 연산량 절약: 벡터화한 비용 계산
    SR = np.stack(slotR)  # 24,3,3
    ax = np.array([0, 0, 1.0])
    polar_mask = np.zeros(len(slotR), bool); polar_mask[list(POLAR)] = True

    def costs(G):
        M = np.einsum("tji,jk,nkl->ntil", SR, G, np.stack(Rl))  # (n,24, 3,3) = P_t^T G R_n  (i,l)
        tr = M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]
        ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
        zc = np.einsum("jk,nk->nj", G, np.stack(Rl)[:, :, 2])  # world optical axis (n,3)
        zs = SR[:, :, 2]  # (24,3)
        axang = np.degrees(np.arccos(np.clip(zc @ zs.T, -1, 1)))
        return np.where(polar_mask[None, :], axang, ang)

    for a in range(len(nodes)):
        for t in range(len(slotR)):
            if t in POLAR:
                continue  # 극점 사진은 yaw 가 임의라 앵커로 부적합
            G = slotR[t] @ Rl[a].T
            C = np.minimum(costs(G), clip_deg)
            r, c = linear_sum_assignment(C)
            tot = C[r, c].sum()
            if tot < best[0]:
                best = (tot, G, dict(zip(r, c)))
    tot, G, asg = best
    # Procrustes 정제 + 재배정
    for _ in range(4):
        C = costs(G)
        Cc = np.minimum(C, clip_deg)
        r, c = linear_sum_assignment(Cc)
        pairs = [(i, t) for i, t in zip(r, c) if C[i, t] < clip_deg * 0.7 and t not in POLAR]
        if len(pairs) >= 3:
            Mt = sum(slotR[t] @ Rl[i].T for i, t in pairs)
            U, _, Vt = np.linalg.svd(Mt)
            G = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        asg = dict(zip(r, c))
    C = costs(G)
    final = {nodes[i]: int(t) for i, t in asg.items() if C[i, t] < clip_deg}
    return G, final, plan


def pattern_dev_deg(R, si, sj, slotR):
    """간선 회전 R(cam i → cam j)이 촬영 패턴이 말하는 상대 회전(P_sj^T P_si)과 얼마나 다른지(도).
    천장·바닥(극점)은 광축 둘레 회전(yaw)이 자유이므로 해당하는 성분만 비교한다. 슬롯을 모르면 None."""
    if si is None or sj is None:
        return None
    pi, pj = si in POLAR, sj in POLAR
    if pi and pj:
        return 0.0
    N = slotR[sj].T @ slotR[si]
    z = np.array([0.0, 0.0, 1.0])
    u, nz = R @ z, N @ z                      # cam i 의 광축을 cam j 좌표로 본 것(추정 / 패턴)
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
    if pj:                                    # j 의 yaw 가 자유 → j 광축과의 각도만 비교
        return abs(ang(u, z) - ang(nz, z))
    if pi:                                    # i 의 yaw 가 자유 → 광축 방향만 비교
        return ang(u, nz)
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(R @ N.T).as_rotvec())))


def gate_edges_by_pattern(edges, n, thr_deg=25.0, max_iter=3):
    """간선 → 초기 포즈 → 슬롯 배정 → 패턴과 어긋난 간선 제거를 반복한다.
    대칭이 있는 장면에서 틀린 간선은 서로 일관된 가짜 구조를 이루지만(삼각형 검사로는 안 갈림), 촬영 패턴과는
    58~176° 어긋난다(맞는 간선은 대부분 25° 이내). 연결성이 크게 줄면 중단한다. 반환: (간선, 진행 기록)."""
    slotR, _ = slot_poses()
    cur, hist = dict(edges), []
    for _ in range(max_iter):
        Rloc, comps = init_rotations(cur, n)
        if not comps or len(comps[0]) < 4:
            break
        comp = comps[0]
        _, asg, _ = assign_slots(Rloc, comp)
        keep = {}
        for (i, j), v in cur.items():
            d = pattern_dev_deg(v[0], asg.get(i), asg.get(j), slotR)
            if d is None or d < thr_deg:
                keep[(i, j)] = v
        hist.append((len(cur), len(keep)))
        if len(keep) == len(cur):
            break
        _, comps2 = init_rotations(keep, n)
        if not comps2 or len(comps2[0]) < max(4, int(0.8 * len(comp))):
            break  # 연결성 보호
        cur = keep
    return cur, hist


# ------------------------------------------------------------------ 번들 조정
def bundle_adjust(Rw0, reg, edges, asg, imshape, hfov0, kps, sigma_scale=10.0, max_per_edge=150, seed=0):
    """Rw0[i]: 세계 프레임 초기 회전(i in reg). 변수: 사진별 회전벡터(우곱) + 공통 hfov."""
    h, w = imshape
    slotR, _ = slot_poses()
    rng = np.random.default_rng(seed)
    idx_of = {i: k for k, i in enumerate(reg)}
    nreg = len(reg)
    # 매치 수집
    EI, EJ, PI, PJ = [], [], [], []
    for (i, j), (R, qi, qj) in edges.items():
        if i not in idx_of or j not in idx_of:
            continue
        sel = np.arange(len(qi))
        if len(sel) > max_per_edge:
            sel = rng.choice(sel, max_per_edge, replace=False)
        EI.append(np.full(len(sel), idx_of[i])); EJ.append(np.full(len(sel), idx_of[j]))
        PI.append(kps[i][qi[sel]]); PJ.append(kps[j][qj[sel]])
    EKEY = [k for k, v in edges.items() if k[0] in idx_of and k[1] in idx_of]
    EID = np.concatenate([np.full(len(a_), n_) for n_, a_ in enumerate(EI)])
    EI, EJ = np.concatenate(EI), np.concatenate(EJ)
    PI, PJ = np.concatenate(PI).astype(np.float64), np.concatenate(PJ).astype(np.float64)
    M = len(EI)
    R0 = np.stack([Rw0[i] for i in reg])
    pri = [(idx_of[i], t) for i, t in asg.items() if i in idx_of]

    def rots(x):
        return R0 @ Rot.from_rotvec(x[: 3 * nreg].reshape(nreg, 3)).as_matrix()

    def proj(Rs, ei, ej, P, f, cx, cy):
        a = np.stack([(P[:, 0] - cx) / f, -(P[:, 1] - cy) / f, np.ones(len(P))], 1)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        p = np.einsum("mij,mj->mi", np.swapaxes(Rs[ej], 1, 2) @ Rs[ei], a)
        z = np.clip(p[:, 2], 0.05, None)  # 카메라 뒤쪽 점의 잔차가 폭발하지 않도록 상한
        return np.stack([f * p[:, 0] / z + cx, cy - f * p[:, 1] / z], 1)

    def resid(x):
        f, cx, cy = intrinsics(w, h, x[-1])
        Rs = rots(x)
        r1 = proj(Rs, EI, EJ, PI, f, cx, cy) - PJ
        r2 = proj(Rs, EJ, EI, PJ, f, cx, cy) - PI
        pr = []
        for k, t in pri:
            if t in POLAR:
                pr.append((Rs[k][:, 2] - slotR[t][:, 2]) * sigma_scale * 2)
            else:
                pr.append(Rot.from_matrix(slotR[t].T @ Rs[k]).as_rotvec() * sigma_scale)
        pr = np.concatenate(pr) if pr else np.zeros(0)
        return np.concatenate([r1.ravel(), r2.ravel(), pr])

    # 희소 구조
    rows, cols = [], []
    base = 0
    for E1, E2 in ((EI, EJ), (EJ, EI)):
        for c in range(2):
            r = base + np.arange(M) * 2 + c
            for E in (EI, EJ):
                for d in range(3):
                    rows.append(r); cols.append(3 * E + d)
            rows.append(r); cols.append(np.full(M, 3 * nreg))
        base += 2 * M
    for n_, (k, t) in enumerate(pri):
        for c in range(3):
            for d in range(3):
                rows.append(np.array([base + c])); cols.append(np.array([3 * k + d]))
        base += 3
    S = coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(base, 3 * nreg + 1)).tocsr()
    x0 = np.concatenate([np.zeros(3 * nreg), [hfov0]])
    lo = np.concatenate([np.full(3 * nreg, -np.inf), [70.0]]); hi = np.concatenate([np.full(3 * nreg, np.inf), [79.0]])
    sol = least_squares(resid, x0, jac_sparsity=S, bounds=(lo, hi), loss="soft_l1", f_scale=2.0,
                        x_scale="jac", max_nfev=60)
    Rs = rots(sol.x)
    f, cx, cy = intrinsics(w, h, sol.x[-1])
    err = np.linalg.norm(proj(Rs, EI, EJ, PI, f, cx, cy) - PJ, axis=1)
    edge_med = {EKEY[e]: float(np.median(err[EID == e])) for e in range(len(EKEY))}
    return ({i: Rs[idx_of[i]] for i in reg}, float(sol.x[-1]),
            {"cost": float(sol.cost), "nfev": int(sol.nfev), "matches": int(M), "edge_med": edge_med})


def level_by_pattern(Rw, asg):
    """슬롯 패턴에 대한 Procrustes: 비극점 배정 사진들의 평균 편향을 제거해 수평을 맞춘다."""
    slotR, _ = slot_poses()
    pairs = [(i, t) for i, t in asg.items() if t not in POLAR and i in Rw]
    if len(pairs) < 3:
        return Rw, 0.0
    Mt = sum(slotR[t] @ Rw[i].T for i, t in pairs)
    U, _, Vt = np.linalg.svd(Mt)
    G2 = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    corr = float(np.degrees(np.linalg.norm(Rot.from_matrix(G2).as_rotvec())))
    return {i: G2 @ R for i, R in Rw.items()}, corr


# ------------------------------------------------------------------ 전체
def run(images_dir, out_png, hfov_grid=(72, 73, 74, 75, 76, 77), min_inl=15, min_ratio=None, place=True, matcher="hybrid", log=print):
    T = {}
    t0 = time.perf_counter()

    def tick(name):
        nonlocal t0
        t = time.perf_counter(); T[name] = round(t - t0, 3); t0 = t

    names, imgs = load_images(images_dir)
    n = len(imgs)
    h, w = imgs[0].shape[:2]
    tick("load")
    if matcher == "hybrid":
        # SIFT(무늬 없는 사진에서도 특징점이 많음, 정밀) + SuperPoint/LightGlue(정확한 대응) 매칭을 합친다
        kp_s, descs = extract_sift(imgs)
        tick("sift")
        m_s = match_all(descs)
        tick("match")
        kp_l, feats = extract_superpoint(imgs)
        tick("superpoint")
        m_l = match_lightglue(feats)
        tick("lightglue")
        kps = [np.vstack([a_, b_]) for a_, b_ in zip(kp_s, kp_l)]
        matches = {}
        for key in set(m_s) | set(m_l):
            i, j = key
            qi, qj = [], []
            if key in m_s:
                qi.append(m_s[key][0]); qj.append(m_s[key][1])
            if key in m_l:
                qi.append(m_l[key][0] + len(kp_s[i])); qj.append(m_l[key][1] + len(kp_s[j]))
            matches[key] = (np.concatenate(qi), np.concatenate(qj))
    elif matcher == "lightglue":
        kps, feats = extract_superpoint(imgs)
        tick("superpoint")
        matches = match_lightglue(feats)
        tick("lightglue")
    else:
        kps, descs = extract_sift(imgs)
        tick("sift")
        matches = match_all(descs)
        tick("match")
    if min_ratio is None:
        min_ratio = {"lightglue": 0.5, "hybrid": 0.3}.get(matcher, 0.0)  # LightGlue/하이브리드만 비율 검증 (SIFT 는 맞는 간선도 비율이 낮음)
    if COARSE_PAIRS and len(matches) > COARSE_PAIRS and len(hfov_grid) > 1:
        # 2단계 화각 탐색: 원 매칭이 많은 상위 쌍으로 화각을 고른 뒤, 전체 쌍은 그 화각 하나로만 RANSAC 한다
        top = dict(sorted(matches.items(), key=lambda kv: -len(kv[1][0]))[:COARSE_PAIRS])
        if COARSE_CAP:  # RANSAC 비용은 매칭 수에 비례하므로, 상위 쌍도 일정 수까지만 무작위로 뽑아 쓴다
            rs = np.random.default_rng(1)
            top = {k: tuple(x[sel] for x in v) for k, v in top.items()
                   for sel in [np.sort(rs.choice(len(v[0]), min(COARSE_CAP, len(v[0])), replace=False))]}
        hf, hscores = best_hfov(pairwise_rotations(kps, top, (h, w), hfov_grid), top, min_inl, min_ratio)
        res = pairwise_rotations(kps, matches, (h, w), (hf,))
    else:
        res = pairwise_rotations(kps, matches, (h, w), hfov_grid)
        hf, hscores = best_hfov(res, matches, min_inl, min_ratio)
    tick("ransac")
    edges = {k: v for k, v in res[hf].items() if edge_ok(k, v, matches, min_inl, min_ratio)}
    n_edges_raw = len(edges)
    edges, gate_hist = gate_edges_by_pattern(edges, n)
    Rloc, comps = init_rotations(edges, n)
    comp = comps[0] if comps else []
    info = {"names": names, "hfov_coarse": hf, "hfov_scores": {str(k): v for k, v in hscores.items()},
            "n_edges": len(edges), "n_edges_raw": n_edges_raw, "gate_hist": gate_hist, "components": [len(c) for c in comps], "timing": T}
    if len(comp) < 4:
        raise RuntimeError(f"연결된 사진이 너무 적음: {info['components']}")
    tick("init")
    G, asg, plan = assign_slots(Rloc, comp)
    tick("assign")
    reg = sorted(i for i in comp if i in asg)
    Rw0 = {i: G @ Rloc[i] for i in reg}
    Rw, hfov, ba = bundle_adjust(Rw0, reg, edges, asg, (h, w), hf, kps)
    bad = [k for k, v in ba["edge_med"].items() if v > 4.0]
    n_pruned = 0
    if bad:
        edges = {k: v for k, v in edges.items() if k not in set(bad)}
        n_pruned = len(bad)
        Rw, hfov, ba = bundle_adjust(Rw, reg, edges, asg, (h, w), hfov, kps)
    ba.pop("edge_med", None)
    ba["pruned_edges"] = n_pruned
    tick("ba")
    Rw, corr = level_by_pattern(Rw, asg)
    info.update({"registered": len(reg), "unregistered": [names[i] for i in range(n) if i not in reg],
                 "assignment": {names[i]: int(asg[i]) for i in reg}, "hfov_est": hfov, "ba": ba,
                 "level_correction_deg": corr})
    reg_all = list(reg)
    if place:
        from .place import place_unregistered
        add, add_slot, pinfo = place_unregistered(imgs, names, reg, Rw, asg, hfov)
        tick("place")
        info["placement"] = pinfo
        for i, R in add.items():
            Rw[i] = R
            reg_all.append(i)
    info["poses"] = {names[i]: np.asarray(Rw[i]).tolist() for i in reg_all}  # 진단용(정답 대조)
    slotR_, _ = slot_poses()
    info["slot_dev_deg"] = {names[i]: round(float(np.degrees(np.arccos(np.clip(Rw[i][:, 2] @ slotR_[asg[i]][:, 2], -1, 1)))
                                                  if asg[i] in POLAR else
                                                  np.linalg.norm(Rot.from_matrix(slotR_[asg[i]].T @ Rw[i]).as_rotvec()) * 180 / np.pi), 2)
                            for i in reg}
    imgs_r = [imgs[i] for i in reg_all]
    Rs = [Rw[i] for i in reg_all]
    gains = estimate_gains(imgs_r, Rs, hfov)
    erp = render_erp(imgs_r, Rs, hfov, gains=gains, feather_power=FINAL_FEATHER_POWER)
    tick("render")
    save_png_atomic(out_png, erp)
    tick("write")
    info["timing"] = T
    info["total_sec"] = round(sum(T.values()), 3)
    return info
