"""12-01 張面（sheet）可化約度：相鄰、共面的面元能不能化約成「共用平面＋成員低維參數」（不重訓；使用者 12-01「可以作看看」）。

想法（使用者）：三角形校正把一整片平面化約成「3 個頂點＋殘差」，而且對平面精確；同樣地把一群共面的面元化約成一個「張面」：
  張面 G 共用：中心 c_G、座標框 (t1, t2, n)_G、顏色均值 mu_G 與 r 維基底 B_G
  成員 i 自己：面內座標 (u_i, v_i)、面內轉角 phi_i、尺度 (s1, s2)_i、不透明度 o_i、顏色係數 a_i（r 維）
  還原：x_i = c_G + u_i*t1 + v_i*t2（高度 h_i = 0）、n_i = ±n_G、color_i = mu_G + B_G*a_i
  成員自由度全留＝只是換座標（等價於現在＋鄰域平面）；要省就得拿掉 h_i、各自法向、顏色維度 => 這裡量拿掉後掉多少。
分群（只用相對門檻，不用場景單位）：八叉樹由粗到細，每格用 opacity 加權的位置 PCA 擬平面；
  成員通過 = |h_i| <= tau * 面元長軸 且 |n_i . n_G| >= cos(theta)；格子通過 = 通過的成員 >= frac 且 >= kmin 顆；
  通過的格子用通過的成員重擬一次再驗；沒通過的面元往下一層（更細的格子）；格子顆數 < kmin 的永遠不會成為成員。
量：
  (a) 多少面元落在張面裡（顆數／opacity 加權）、張面大小
  (b) 把成員壓到張面上（高度 0、共用法向；再把顏色換成每張面的 r 維）後的渲染保真度（對原模型的渲染，只算原模型 alpha > 0.5 的像素）；
      --eval_test：MatrixCity test 741 幀對 GT（只對 --blocks all 有意義）
  (c) 存檔參數量（每顆 float 數；張面本身的開銷也算進去）
  (d) 如果張面直接當一個渲染基元（面內外接矩形）：tile 配對數少多少 = 渲染端的天花板（每個配對的成本會變，這只是上限）
用法：
  本機：python tools/probe/sheet_reduce_1201.py --ckpt outputs/lab/view_base10/checkpoints/view_base10.ckpt --blocks 1
  lab ：python tools/probe/sheet_reduce_1201.py --ckpt outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt --blocks all --eval_test --no_fid
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--train_dir", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2")
ap.add_argument("--partition", default="data/matrix_city/aerial/train/block_all/partition/partitions-dim_4_4_visibility_0.08/partitions.pt")
ap.add_argument("--blocks", nargs="+", default=["all"], help="分區檔裡的塊號（聯集）；all＝整個模型")
ap.add_argument("--settings", nargs="+", default=["10:0.25", "20:0.5", "30:1.0"],
                help="法向夾角上限（度）:離面距離上限（倍面元長軸）")
ap.add_argument("--kmin", type=int, default=8, help="張面至少幾顆")
ap.add_argument("--frac", type=float, default=0.8, help="格子內通過的比例下限")
ap.add_argument("--ranks", type=int, nargs="+", default=[-1, 0, 1, 2, 4, 8], help="顏色每張面的維度；-1＝顏色不壓（只壓幾何）")
ap.add_argument("--views", type=int, default=30, help="保真度：區域訓練相機均勻取幾台")
ap.add_argument("--pair_views", type=int, default=20)
ap.add_argument("--no_fid", action="store_true")
ap.add_argument("--eval_test", action="store_true")
ap.add_argument("--eval_ranks", type=int, nargs="+", default=None, help="GT 評測只跑這些顏色維度（預設＝--ranks）")
ap.add_argument("--test_stride", type=int, default=1)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.general_utils import build_rotation
import eval_official_test as eot

dev = torch.device("cuda")
torch.manual_seed(0)
t_load = time.time()
# 先在 CPU 上裁區域再建模型（本機 6 GB 放不下整個合併模型）
_ck = torch.load(a.ckpt, map_location="cpu")
_ck.pop("optimizer_states", None)
_sd = _ck["state_dict"]
_pre = "gaussian_model.gaussians."
N_all = _sd[_pre + "means"].shape[0]
cam_names = None
if a.blocks != ["all"]:
    from internal.utils.citygs_partitioning_utils import CityGSPartitioning, PartitionCoordinates
    P = torch.load(a.partition, map_location="cpu")
    ids = P["partition_coordinates"]["id"]; pdir = os.path.dirname(a.partition)
    blks = [int(b) for b in a.blocks]
    cam_names = set()
    for b in blks:
        x, y = int(ids[b][0]), int(ids[b][1])
        with open(os.path.join(pdir, f"{x:03d}_{y:03d}.txt")) as f:
            cam_names |= {ln.strip() for ln in f if ln.strip()}
    coords = PartitionCoordinates(id=P["partition_coordinates"]["id"], xy=P["partition_coordinates"]["xy"])
    boxes = coords.get_bounding_boxes(P["scene_config"]["partition_size"], enlarge=0.)
    Rp = P["extra_data"]["rotation_transform"][:3, :3].float()
    xy = (_sd[_pre + "means"].float() @ Rp.T)[:, :2]
    km = CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=boxes, coordinates=xy)[blks].any(0)
    for k in list(_sd.keys()):
        if k.startswith(_pre) and _sd[k].ndim >= 1 and _sd[k].shape[0] == N_all:
            _sd[k] = _sd[k][km].contiguous()
    del xy, km
assert "outside_pool" not in _ck, "有塊外池的 ckpt 未支援"
model = GaussianModelLoader.initialize_model_from_checkpoint(_ck, dev)
renderer = GaussianModelLoader.initialize_renderer_from_checkpoint(_ck, "validation", dev)
model.eval(); renderer.eval(); model.pre_activate_all_properties()
U = _ck["sh_basis"]["U"].to(dev).float() if "sh_basis" in _ck else None        # [15, K]（低維 SH 存檔；正交）
del _ck, _sd
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
orig = {k: v.detach() for k, v in model.properties.items()}
model.properties = orig
N = orig["means"].shape[0]
print(f"[模型] {a.ckpt}｜全部 {N_all:,} 顆 -> 區域 {N:,} 顆｜塊 {a.blocks}｜載入 {time.time() - t_load:.0f} s｜屬性 "
      + "、".join(f"{k}{tuple(v.shape[1:])}" for k, v in orig.items()), flush=True)

X = orig["means"].float()
Q = F.normalize(orig["rotations"].float(), dim=1)
S = orig["scales"].float()                                   # 已激活 [N,2]
O = orig["opacities"].float().reshape(-1)                    # 已激活
Rm = build_rotation(Q)
TU, TV, NR = Rm[:, :, 0], Rm[:, :, 1], Rm[:, :, 2]
SMAX = S.max(1).values
del Rm

# 顏色：DC 3 ＋ 低維係數 3K（展開版 = U @ 係數；U 正交 => 在係數空間做 PCA 與在展開空間等價）
SH = orig["shs"].float()                                     # [N,16,3]（loader 展開過）
if U is not None:
    K = U.shape[1]
    COEF = torch.einsum("lk,nlc->nkc", U, SH[:, 1:, :])      # [N,K,3]
    back_err = (torch.einsum("lk,nkc->nlc", U, COEF) - SH[:, 1:, :]).abs().max().item()
    print(f"[SH] 低維基底 U {tuple(U.shape)}：展開 -> 投回 -> 展開 最大誤差 {back_err:.2e}", flush=True)
else:
    K = SH.shape[1] - 1
    COEF = SH[:, 1:, :]
VCOL = torch.cat([SH[:, 0, :], COEF.reshape(N, -1)], 1)      # [N, D]
D = VCOL.shape[1]
del COEF
BASE_PP = 3 + 4 + 2 + 1 + D                                  # 現行每顆存的 float：位置 3、四元數 4、尺度 2、不透明 1、顏色 D
print(f"[參數] 現行每顆 {BASE_PP} 個 float（位置 3＋四元數 4＋尺度 2＋不透明 1＋顏色 {D}）", flush=True)


# ── 分群 ──
def fit_planes(idx, cid, C):
    w = O[idx].double()
    x = X[idx].double()
    W = torch.zeros(C, device=dev, dtype=torch.float64).index_add_(0, cid, w).clamp_min(1e-12)
    mu = torch.zeros(C, 3, device=dev, dtype=torch.float64).index_add_(0, cid, w[:, None] * x) / W[:, None]
    d = x - mu[cid]
    M2 = torch.zeros(C, 3, 3, device=dev, dtype=torch.float64).index_add_(0, cid, w[:, None, None] * d[:, :, None] * d[:, None, :])
    ev, evec = torch.linalg.eigh(M2 / W[:, None, None])       # 升冪
    return mu.float(), evec[:, :, 0].float().contiguous(), evec[:, :, 2].float().contiguous(), evec[:, :, 1].float().contiguous()


def member_ok(idx, cid, c, n, cos_t, tau):
    h = ((X[idx] - c[cid]) * n[cid]).sum(1)
    dn = (NR[idx] * n[cid]).sum(1).abs()
    return (h.abs() <= tau * SMAX[idx]) & (dn >= cos_t)


def grow(theta_deg, tau, kmin=a.kmin, frac=a.frac):
    cos_t = math.cos(math.radians(theta_deg))
    lo = X.min(0).values; ext = (X.max(0).values - lo).max().clamp_min(1e-9)
    qi = ((X - lo) / ext * (2 ** 20 - 1)).long().clamp(0, 2 ** 20 - 1)
    sid = torch.full((N,), -1, dtype=torch.long, device=dev)
    fr = {"c": [], "n": [], "t1": [], "t2": [], "lvl": []}
    nS = 0
    free = torch.arange(N, device=dev)
    lvl_members = {}
    for L in range(1, 21):
        if free.numel() < kmin:
            break
        q = qi[free] >> (20 - L)
        key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
        _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        big = cnt[inv] >= kmin
        free = free[big]                                       # 格子 < kmin 的面元：更細的格子只會更小 => 永遠不會成為成員
        if free.numel() == 0:
            break
        _, cid = torch.unique(inv[big], return_inverse=True)
        C = int(cid.max()) + 1
        c, n, t1, t2 = fit_planes(free, cid, C)
        ok = member_ok(free, cid, c, n, cos_t, tau)
        pc = torch.zeros(C, device=dev).index_add_(0, cid, ok.float())
        tc = torch.zeros(C, device=dev).index_add_(0, cid, torch.ones_like(ok, dtype=torch.float))
        acc = (pc >= frac * tc) & (pc >= kmin)
        sel = ok & acc[cid]
        if not sel.any():
            continue
        idx2 = free[sel]
        _, cid2 = torch.unique(cid[sel], return_inverse=True)
        C2 = int(cid2.max()) + 1
        c2, n2, t12, t22 = fit_planes(idx2, cid2, C2)          # 用通過的成員重擬
        ok2 = member_ok(idx2, cid2, c2, n2, cos_t, tau)
        cnt2 = torch.zeros(C2, device=dev).index_add_(0, cid2, ok2.float())
        good = ok2 & (cnt2[cid2] >= kmin)
        if not good.any():
            continue
        ug, gid = torch.unique(cid2[good], return_inverse=True)
        sid[idx2[good]] = nS + gid
        for k_, v_ in (("c", c2), ("n", n2), ("t1", t12), ("t2", t22)):
            fr[k_].append(v_[ug])
        fr["lvl"].append(torch.full((ug.numel(),), L, device=dev))
        nS += ug.numel()
        lvl_members[L] = int(good.sum())
        taken = torch.zeros(N, dtype=torch.bool, device=dev); taken[idx2[good]] = True
        free = free[~taken[free]]
    if nS == 0:
        return sid, None, lvl_members
    return sid, {k_: torch.cat(v_) for k_, v_ in fr.items()}, lvl_members


def quat_mul(p, q):
    pw, pv = p[:, :1], p[:, 1:]
    qw, qv = q[:, :1], q[:, 1:]
    return torch.cat([pw * qw - (pv * qv).sum(1, keepdim=True), pw * qv + qw * pv + torch.cross(pv, qv, dim=1)], 1)


def geo_snap(sid, fr):
    m = sid >= 0
    g = sid[m]
    n_s, c_s = fr["n"][g], fr["c"][g]
    x = X[m]
    h = ((x - c_s) * n_s).sum(1, keepdim=True)
    ni = NR[m]
    sg = torch.where((ni * n_s).sum(1, keepdim=True) >= 0, 1.0, -1.0)
    tgt = n_s * sg
    d = (ni * tgt).sum(1, keepdim=True)
    qr = F.normalize(torch.cat([1 + d, torch.cross(ni, tgt, dim=1)], 1), dim=1)   # 把 ni 轉到 tgt 的最小旋轉
    qn = F.normalize(quat_mul(qr, Q[m]), dim=1)
    chk = (build_rotation(qn)[:, :, 2] - tgt).abs().max().item() if qn.shape[0] else 0.0
    means = orig["means"].clone(); rots = orig["rotations"].clone()
    means[m] = (x - h * n_s).to(means.dtype)
    rots[m] = qn.to(rots.dtype)
    return means, rots, chk, float(h.abs().div(SMAX[m, None]).median()) if qn.shape[0] else 0.0


def color_compress(sid, nS, r, chunk=400_000):
    """每張面：mu_G ＋ 前 r 個主成分（成員各存 r 個係數）；r = -1 不壓。回傳新的 shs [N,16,3]。"""
    if r < 0:
        return orig["shs"]
    m = sid >= 0
    g = sid[m]
    V = VCOL[m]
    cnt = torch.bincount(g, minlength=nS).clamp_min(1).float()
    mu = torch.zeros(nS, D, device=dev).index_add_(0, g, V) / cnt[:, None]
    Z = V - mu[g]
    if r == 0:
        Vn = mu[g]
    else:
        cov = torch.zeros(nS, D, D, device=dev)
        for s in range(0, Z.shape[0], chunk):
            z = Z[s:s + chunk]
            cov.index_add_(0, g[s:s + chunk], z[:, :, None] * z[:, None, :])
        B = torch.empty(nS, D, r, device=dev)
        for s in range(0, nS, 100_000):
            _, ev = torch.linalg.eigh(cov[s:s + 100_000].double())
            B[s:s + 100_000] = ev[:, :, -r:].float()
        del cov
        Vn = torch.empty_like(Z)
        for s in range(0, Z.shape[0], chunk):
            b = B[g[s:s + chunk]]
            coef = torch.einsum("nd,ndr->nr", Z[s:s + chunk], b)
            Vn[s:s + chunk] = mu[g[s:s + chunk]] + torch.einsum("nr,ndr->nd", coef, b)
        del B
    del Z, V
    # ★ 12-01 全場景（1,600 萬顆）OOM：不再複製整份 VCOL 再 cat；只把成員那幾列寫回 orig 的複本
    out = orig["shs"].clone()
    idx = torch.nonzero(m).squeeze(1)
    for s in range(0, idx.shape[0], chunk):
        ii = idx[s:s + chunk]; vn = Vn[s:s + chunk]
        co = vn[:, 3:].reshape(-1, K, 3)
        out[ii, 0, :] = vn[:, :3].to(out.dtype)
        out[ii, 1:, :] = (torch.einsum("lk,nkc->nlc", U, co) if U is not None else co).to(out.dtype)
    del Vn
    return out


def n_params(sid, nS, r):
    M = int((sid >= 0).sum())
    col_m = D if r < 0 else r
    col_s = 0 if r < 0 else D + D * r
    return M * (6 + col_m) + (N - M) * BASE_PP + nS * (3 + 4 + col_s)


# ── 相機 ──
names0, cams0 = eot.load_test_cameras(a.train_dir, 1.2)
sel_all = [i for i, n in enumerate(names0) if cam_names is None or n in cam_names]
bg = torch.zeros(3, device=dev)


def pick(k):
    return [sel_all[int(round(j))] for j in np.linspace(0, len(sel_all) - 1, min(k, len(sel_all)))]


fid_idx = pick(a.views)
pair_idx = pick(a.pair_views)
print(f"[相機] 區域訓練相機 {len(sel_all):,} 台：保真度取 {len(fid_idx)}、配對數取 {len(pair_idx)}", flush=True)

ref = []
if not a.no_fid:
    with torch.no_grad():
        for i in fid_idx:
            out = renderer(cams0[i].to_device(dev), model, bg_color=bg)
            ref.append((out["render"].clamp(0, 1).cpu(), (out["rend_alpha"] > 0.5).cpu()))


def fidelity(props):
    """所有保真度視角合起來算（只算原模型 alpha > 0.5 的像素；沒有這種像素的視角自然不計）。"""
    model.properties = props
    sse, sad, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for (rimg, rm), i in zip(ref, fid_idx):
            img = renderer(cams0[i].to_device(dev), model, bg_color=bg)["render"].clamp(0, 1)
            rimg_d, rm_d = rimg.to(dev), rm.to(dev).expand_as(img)
            dd = (img - rimg_d)[rm_d]
            sse += float((dd.double() ** 2).sum()); sad += float(dd.double().abs().sum()); cnt += dd.numel()
    model.properties = orig
    if cnt == 0:
        return float("nan"), float("nan")
    return float(-10 * math.log10(max(sse / cnt, 1e-12))), sad / cnt


# ── tile 配對數（天花板）──
def tiles_of(corners, cam):
    W2C = cam.world_to_camera.to(dev).float()
    pc = corners @ W2C[:3, :3] + W2C[3, :3]
    z = pc[..., 2]
    ok = (z > 0.2).all(1)
    u = cam.fx.to(dev) * pc[..., 0] / z.clamp_min(1e-6) + cam.cx.to(dev)
    v = cam.fy.to(dev) * pc[..., 1] / z.clamp_min(1e-6) + cam.cy.to(dev)
    Wd, Hd = float(cam.width), float(cam.height)
    u0, u1 = u.min(1).values.clamp(0, Wd - 1), u.max(1).values.clamp(0, Wd - 1)
    v0, v1 = v.min(1).values.clamp(0, Hd - 1), v.max(1).values.clamp(0, Hd - 1)
    inside = ok & (u.max(1).values >= 0) & (u.min(1).values <= Wd - 1) & (v.max(1).values >= 0) & (v.min(1).values <= Hd - 1)
    nt = ((torch.floor(u1 / 16) - torch.floor(u0 / 16) + 1) * (torch.floor(v1 / 16) - torch.floor(v0 / 16) + 1))
    return torch.where(inside, nt, torch.zeros_like(nt))


rr = torch.sqrt((2 * torch.log((255 * O).clamp_min(1.0))))         # alpha >= 1/255 的半徑（倍尺度）
sgn = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], device=dev, dtype=torch.float)
CORN = X[:, None, :] + (sgn[None, :, 0:1] * (rr * S[:, 0])[:, None, None]) * TU[:, None, :] \
    + (sgn[None, :, 1:2] * (rr * S[:, 1])[:, None, None]) * TV[:, None, :]   # [N,4,3]


def pair_ratio(sid, fr):
    m = sid >= 0
    g = sid[m]
    nS = fr["c"].shape[0]
    rel = CORN[m] - fr["c"][g][:, None, :]
    uu = (rel * fr["t1"][g][:, None, :]).sum(2); vv = (rel * fr["t2"][g][:, None, :]).sum(2)
    big = torch.finfo(torch.float).max
    umin = torch.full((nS,), big, device=dev).scatter_reduce(0, g, uu.min(1).values, "amin")
    umax = torch.full((nS,), -big, device=dev).scatter_reduce(0, g, uu.max(1).values, "amax")
    vmin = torch.full((nS,), big, device=dev).scatter_reduce(0, g, vv.min(1).values, "amin")
    vmax = torch.full((nS,), -big, device=dev).scatter_reduce(0, g, vv.max(1).values, "amax")
    c, t1, t2 = fr["c"], fr["t1"], fr["t2"]
    SC = torch.stack([c + umin[:, None] * t1 + vmin[:, None] * t2, c + umin[:, None] * t1 + vmax[:, None] * t2,
                      c + umax[:, None] * t1 + vmin[:, None] * t2, c + umax[:, None] * t1 + vmax[:, None] * t2], 1)
    rat, base_med = [], []
    for i in pair_idx:
        cam = cams0[i]
        ts = tiles_of(CORN, cam)
        tsh = tiles_of(SC, cam)
        b = float(ts.sum())
        if b <= 0:
            continue
        rat.append((float(ts[~m].sum()) + float(tsh.sum())) / b)
        base_med.append(float(ts[ts > 0].median()) if (ts > 0).any() else 0.0)
    area = ((umax - umin) * (vmax - vmin))
    return float(np.median(rat)), float(np.median(base_med)), area


# ── 主迴圈 ──
if ref:
    p0, _ = fidelity(orig)
    print(f"[保真] 自我檢查：原模型對自己 {p0:.1f} dB（應為上限 120）", flush=True)

# ── MatrixCity test 741 幀對 GT ──
if a.eval_test:
    from PIL import Image
    from internal.utils.ssim import ssim as ssim_fn
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    names, cams = eot.load_test_cameras(a.test_dir, 1.2)
    tsel = list(range(0, len(names), a.test_stride))
    lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
    gts = {}

    def gt_of(i, like):
        if i not in gts:
            pil = Image.open(os.path.join(a.test_dir, "images_1.2", names[i])).convert("RGB")
            if pil.size != (like.shape[2], like.shape[1]):
                pil = pil.resize((like.shape[2], like.shape[1]), Image.LANCZOS)
            gts[i] = torch.from_numpy(np.array(pil, np.uint8)).permute(2, 0, 1).contiguous()
        return gts[i].to(dev).float() / 255.

    def evaluate(label, props):
        model.properties = props
        ps, ss, ls = [], [], []
        with torch.no_grad():
            for i in tsel:
                out = renderer(cams[i].to_device(dev), model, bg_color=bg)["render"].clamp(0, 1)
                gt = gt_of(i, out)
                ps.append(float(-10 * torch.log10(((out - gt) ** 2).mean().clamp_min(1e-12))))
                ss.append(float(ssim_fn(out, gt))); ls.append(float(lpips_fn(out[None], gt[None])))
        model.properties = orig
        print(f"[GT] {label:<34} PSNR {np.mean(ps):.3f}  SSIM {np.mean(ss):.4f}  LPIPS {np.mean(ls):.4f}", flush=True)

    print(f"\n=== MatrixCity test {len(tsel)} 幀（★ 12-01 每組門檻算完就評，不留整份壓平結果，避免全場景 OOM）===", flush=True)
    evaluate("不壓", orig)
    EVR = a.eval_ranks if a.eval_ranks is not None else a.ranks

results = []
for st in a.settings:
    th, tau = (float(v) for v in st.split(":"))
    t0 = time.time()
    sid, fr, lvl = grow(th, tau)
    torch.cuda.synchronize(); tg = time.time() - t0
    if fr is None:
        print(f"[張面] 夾角 {th:g}° 距離 {tau:g}x：沒有任何張面", flush=True)
        continue
    nS = fr["c"].shape[0]
    m = sid >= 0
    M = int(m.sum())
    sz = torch.bincount(sid[m], minlength=nS).float()
    wfrac = float(O[m].sum() / O.sum())
    q = torch.quantile(sz, torch.tensor([0.5, 0.9, 0.99], device=dev)).tolist()
    wsz = float((sz * sz).sum() / sz.sum())                    # 成員所在張面大小的平均（以成員計）
    lv = "、".join(f"L{k}:{100 * v / max(M, 1):.0f}%" for k, v in sorted(lvl.items()) if v > 0.01 * M)
    print(f"\n[張面] 夾角 {th:g}° 距離 {tau:g}x 長軸｜{nS:,} 張｜成員 {M:,}／{N:,}（{100 * M / N:.1f}%，opacity 加權 {100 * wfrac:.1f}%）｜"
          f"每張顆數 中位 {q[0]:.0f}、p90 {q[1]:.0f}、p99 {q[2]:.0f}、以成員計平均 {wsz:.0f}｜層級 {lv}｜分群 {tg:.1f} s", flush=True)
    means_s, rots_s, chk, hmed = geo_snap(sid, fr)
    print(f"[張面] 壓平：成員離面距離中位 {hmed:.3f} 倍長軸；法向轉正後最大誤差 {chk:.1e}", flush=True)
    pr, bmed, area = pair_ratio(sid, fr)
    print(f"[配對] 張面當一個渲染基元：tile 配對數 = 現在的 {100 * pr:.1f}%（每顆面元的 tile 數中位 {bmed:.0f}）", flush=True)
    row = dict(theta=th, tau=tau, nS=nS, M=M, pair=pr)
    for r in a.ranks:
        shs_r = color_compress(sid, nS, r)
        props = dict(orig, means=means_s, rotations=rots_s, shs=shs_r)
        npar = n_params(sid, nS, r)
        txt = f"[參數] 顏色 {'不壓' if r < 0 else f'{r} 維'}：每顆平均 {npar / N:.1f} 個 float（現行 {BASE_PP}；{100 * (npar / (N * BASE_PP) - 1):+.1f}%）"
        if ref:
            pf, md = fidelity(props)
            txt += f"｜[保真] 對原模型渲染 PSNR {pf:.2f} dB、平均絕對差 {md:.4f}"
            row[f"fid{r}"] = pf
        row[f"par{r}"] = npar / (N * BASE_PP) - 1
        print(txt, flush=True)
        if a.eval_test and r in EVR:
            evaluate(f"{th:g}°/{tau:g}x 顏色{'不壓' if r < 0 else f'{r}維'}（參數 {100 * row[f'par{r}']:+.1f}%）", props)
        del shs_r, props
        torch.cuda.empty_cache()
    if ref:   # 只壓顏色（幾何不動）——拆開兩者的貢獻
        for r in [x for x in a.ranks if x >= 0][:2]:
            pf, md = fidelity(dict(orig, shs=color_compress(sid, nS, r)))
            print(f"[保真] 只壓顏色 {r} 維（幾何不動）：PSNR {pf:.2f} dB", flush=True)
    results.append(row)
    del sid, fr, means_s, rots_s
    torch.cuda.empty_cache()

print("DONE", flush=True)
