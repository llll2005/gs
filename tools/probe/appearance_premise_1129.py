"""11-29 Gemini 第二份外觀回覆的前提量測（不訓練；lab GPU）。紀錄：`紀錄/給Gemini_外觀參數化_1129.md` §7、`紀錄/實驗分析/46` 方向 4。

C 「閉式基底＝學出來的子空間？」：對沒有限制 SH 的訓練結果（MatrixCity SH 2 階 b1／b4、Mill-19 SH 3 階）把每顆每色版的高階係數當樣本做 PCA，
   和相機幾何算的可觀測基底（M̄ 的 Schur 特徵向量）比：同 k 維時抓到的係數能量（PCA＝最優上限）、子空間重疊（主角 cos² 平均）。
A 「法向錨定＋全域太陽」：最終版（SH 8 維）每顆的無彩視角項 g(d) 當目標，在它被訓練相機看到的方向上擬合
      g ≈ b + ρs·F + ρg·S，F＝(1−|n·v|)^5（Schlick）、S＝max(n'·h,0)^α、h＝normalize(v＋l_sun)，l_sun、α 全場景共用（格點搜尋）；
   和同參數個數的「白色可觀測基底前 k 維」比解釋的能量；再把每顆換成擬合結果評 MatrixCity test（每 --stride 幀取一）。
B 「稀疏」：每顆無彩視角項的 RMS 分布；把 RMS < 1/255、2/255 的視角項拿掉的畫質。
⚠ 看得到的方向只用「投影落在影像內、在相機前方」判斷，沒有算遮擋（三種模型一樣，只影響擬合用的方向集合）。
用法（lab，cwd＝gs）：python tools/probe/appearance_premise_1129.py [--parts C A]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt")
ap.add_argument("--train_dir", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2")
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--nsample", type=int, default=100000)
ap.add_argument("--ncam", type=int, default=512)
ap.add_argument("--ndir", type=int, default=48)
ap.add_argument("--chunk", type=int, default=20000)
ap.add_argument("--parts", nargs="+", default=["C", "A"])
a = ap.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)
torch.set_grad_enabled(False)   # ★ 模型參數帶 requires_grad：不關的話 A2 逐批寫進 bA 會把每批的計算圖都留住（11-29 第一次跑 OOM）
from internal.utils.sh_utils import eval_sh_basis16, C0


def schur_basis(npz, R):
    Mb = torch.from_numpy(np.load(npz)["Mbar"]).double()
    m00, m0r, Mrr = Mb[0, 0], Mb[0, 1:], Mb[1:, 1:]
    S = (Mrr - torch.outer(m0r, m0r) / m00)[:R, :R]
    es, U = torch.linalg.eigh(S)
    return es.flip(0), U.flip(1)


# ---------------------------------------------------------------- C
if "C" in a.parts:
    print("\n=== C：沒有限制 SH 的訓練結果，PCA（資料驅動、LowRankSH 式）vs 相機幾何的可觀測基底 ===", flush=True)
    print("  每顆（不透明度 > 0.5）每色版的高階係數當一個樣本；能量＝Σ 係數²（SH 基底正交 => 等於顏色函數在球面上的 L2 能量）", flush=True)
    runs = [("MatrixCity b1 SH 2 階", "outputs/lab/st1128_shd2/blocks/block_1/checkpoints/epoch=21-step=17000.ckpt", "configs/sh_basis_matrixcity_aerial_l2.npz", [3, 5]),
            ("MatrixCity b4 SH 2 階", (sorted(__import__("glob").glob("outputs/lab/st1128_shd2/blocks/block_4/checkpoints/*.ckpt")) or ["(缺)"])[-1], "configs/sh_basis_matrixcity_aerial_l2.npz", [3, 5]),
            ("Mill-19 building SH 3 階", "outputs/lab/mill19_building_s1122/checkpoints/merged.ckpt", "data/mill19/building_ours/sh_basis_global.npz", [7, 9]),
            ("Mill-19 rubble SH 3 階", "outputs/lab/mill19_rubble_s1122/checkpoints/merged.ckpt", "data/mill19/rubble_ours/sh_basis_global.npz", [7, 9])]
    for lab, ck, npz, ks in runs:
        if not (os.path.exists(ck) and os.path.exists(npz)):
            print(f"  {lab}：缺檔，跳過（{ck}／{npz}）", flush=True)
            continue
        c = torch.load(ck, map_location="cpu", weights_only=False)
        if c.get("sh_basis") is not None:
            print(f"  {lab}：這個 ckpt 已經是低維 SH，跳過", flush=True)
            continue
        sd = c["state_dict"]; del c
        rest = sd["gaussian_model.gaussians.shs_rest"].double()
        op = torch.sigmoid(sd["gaussian_model.gaussians.opacities"].double().view(-1))
        R = rest.shape[1]
        Xs = rest[op > 0.5].permute(0, 2, 1).reshape(-1, R).to(dev)
        G = Xs.T @ Xs; tot = float(torch.trace(G))
        ev, V = torch.linalg.eigh(G); ev, V = ev.flip(0), V.flip(1)
        Xc = Xs - Xs.mean(0, keepdim=True); Gc = Xc.T @ Xc; totc = float(torch.trace(Gc))
        evc, Vc = torch.linalg.eigh(Gc); Vc = Vc.flip(1)
        es, U = schur_basis(npz, R); U = U.to(dev)
        print(f"\n  {lab}：{int((op > 0.5).sum()):,} 顆 x 3 色版、每個樣本 {R} 維｜PCA 特徵值（%）"
              + " ".join(f"{100 * float(x) / tot:.2g}" for x in ev) + "｜可觀測基底 Schur 特徵值（相對）"
              + " ".join(f"{float(x / es[0]):.2g}" for x in es), flush=True)
        for k in ks:
            Vk, Uk, Vck = V[:, :k], U[:, :k], Vc[:, :k]
            e_pca = float(torch.trace(Vk.T @ G @ Vk)) / tot; e_geo = float(torch.trace(Uk.T @ G @ Uk)) / tot
            ec_pca = float(torch.trace(Vck.T @ Gc @ Vck)) / totc; ec_geo = float(torch.trace(Uk.T @ Gc @ Uk)) / totc
            ov = float((Vk.T @ Uk).pow(2).sum()) / k; ovc = float((Vck.T @ Uk).pow(2).sum()) / k
            print(f"    k={k}：係數能量 PCA {100 * e_pca:.2f}%｜相機幾何基底 {100 * e_geo:.2f}%｜子空間重疊 {ov:.3f}"
                  f"｜（去平均，LowRankSH 的做法）PCA {100 * ec_pca:.2f}%／幾何 {100 * ec_geo:.2f}%／重疊 {ovc:.3f}", flush=True)
        del sd, rest, Xs, Xc
        torch.cuda.empty_cache()

if "A" not in a.parts:
    print("DONE", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- A／B
from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.colmap import read_cameras_binary
from internal.utils.colmap_fast import read_images_binary_light
from internal.utils.general_utils import build_rotation
from internal.utils.ssim import ssim as ssim_fn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import eval_official_test as eot

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
Ub = ck["sh_basis"]["U"].float().to(dev)                              # [15, K]
del ck
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
props = {k: v.detach() for k, v in model.properties.items()}
X = props["means"].float(); SH = props["shs"].float()                  # [N,16,3]（loader 已展開）
assert SH.shape[1] == 16, SH.shape
N = X.shape[0]
nrm = build_rotation(props["rotations"].float())[:, :, 2].contiguous()             # 面元法向＝旋轉第三欄
op = props["opacities"].float().view(-1)
print(f"\n[模型] N={N:,}｜不透明度範圍 {float(op.min()):.3f}～{float(op.max()):.3f}｜基底 U {tuple(Ub.shape)}", flush=True)

imgs = read_images_binary_light(os.path.join(a.train_dir, "sparse/0/images.bin"))
cams = read_cameras_binary(os.path.join(a.train_dir, "sparse/0/cameras.bin"))
keys = sorted(imgs)
g_ = torch.Generator().manual_seed(0)
pick = [keys[i] for i in torch.randperm(len(keys), generator=g_)[:a.ncam].tolist()]
Rw = torch.tensor(np.stack([imgs[k].qvec2rotmat() for k in pick]), dtype=torch.float32, device=dev)
tw = torch.tensor(np.stack([imgs[k].tvec for k in pick]), dtype=torch.float32, device=dev)
Cc = -(Rw.transpose(1, 2) @ tw[:, :, None])[:, :, 0]                  # 相機中心
intr = []
for k in pick:
    c = cams[imgs[k].camera_id]; p = c.params
    fx, fy, cx, cy = (p[0], p[0], p[1], p[2]) if c.model == "SIMPLE_PINHOLE" else (p[0], p[1], p[2], p[3])
    intr.append((fx, fy, cx, cy, c.width, c.height))
intr = torch.tensor(intr, dtype=torch.float32, device=dev)
print(f"[相機] 訓練相機隨機 {len(pick)} 台（共 {len(keys)}）當擬合用的方向集合；每顆最多 {a.ndir} 個看得到的方向", flush=True)


def dirs_for(idx):
    P = X[idx]
    pc = torch.einsum("cij,nj->nci", Rw, P) + tw[None]
    z = pc[..., 2]; zc = z.clamp_min(1e-6)
    u = pc[..., 0] / zc * intr[:, 0] + intr[:, 2]; v = pc[..., 1] / zc * intr[:, 1] + intr[:, 3]
    vis = (z > 1e-4) & (u >= 0) & (u < intr[:, 4]) & (v >= 0) & (v < intr[:, 5])
    key = torch.rand(vis.shape, device=dev) + vis.float()
    tv, ti = key.topk(a.ndir, dim=1)
    m = tv > 1.0
    d = P[:, None, :] - Cc[ti]
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)               # SH 用的方向＝相機 → 點（同光柵器）
    return d, m


def feats(idx, d):
    B = eval_sh_basis16(d)                                             # [n,M,16]
    f = torch.einsum("nmj,njc->nmc", B[..., 1:], SH[idx, 1:, :])         # 高階 SH 的視角項 [n,M,3]
    phi = B[..., 1:] @ Ub                                              # 白色可觀測基底的方向函數 [n,M,K]
    v = -d
    nd = (nrm[idx][:, None, :] * v).sum(-1)
    n2 = nrm[idx][:, None, :] * torch.where(nd >= 0, 1.0, -1.0)[..., None]   # 面元雙面：取朝向相機那一面
    F = (1 - nd.abs()).clamp(0, 1) ** 5
    return f, phi, v, n2, F


def lsq(A, y, m):
    w = m.float()
    Aw = A * w[..., None]
    G = Aw.transpose(1, 2) @ A
    G = G + 1e-6 * (G.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-12))[:, None, None] * torch.eye(A.shape[-1], device=dev)
    beta = torch.linalg.solve(G, Aw.transpose(1, 2) @ y[..., None])
    res = ((A @ beta)[..., 0] - y) * w
    return (res ** 2).sum(1), beta[..., 0]


def fib_sphere(n):
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1 - 2 * i / n; r = (1 - z * z).clamp_min(0).sqrt(); t = math.pi * (3 - math.sqrt(5)) * i
    return torch.stack([r * torch.cos(t), r * torch.sin(t), z], -1).to(dev)


def sunS(v, n2, l, al):
    h = v + l
    h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (n2 * h).sum(-1).clamp_min(0) ** al


# ---- A1：取樣統計
cand = torch.nonzero(op > 0.5)[:, 0]
samp = cand[torch.randperm(cand.numel(), device=dev)[:a.nsample]]
G_, M_, V_, N2_, F_, PHI_, EF_, ET_ = [], [], [], [], [], [], [], []
for s0 in range(0, samp.numel(), a.chunk):
    idx = samp[s0:s0 + a.chunk]
    d, m = dirs_for(idx)
    f, phi, v, n2, F = feats(idx, d)
    g = f.mean(-1)
    w = m.float(); cnt = w.sum(1).clamp_min(1)
    fm = (f * w[..., None]).sum(1, keepdim=True) / cnt[:, None, None]
    EF_.append((((f - fm) ** 2).sum(-1) * w).sum(1))                     # 全部（含彩色）視角能量
    gm = (g * w).sum(1, keepdim=True) / cnt[:, None]
    ET_.append(3 * (((g - gm) ** 2) * w).sum(1))                         # 無彩部分（三個色版都算）
    G_.append(g); M_.append(m); V_.append(v); N2_.append(n2); F_.append(F); PHI_.append(phi)
g = torch.cat(G_); m = torch.cat(M_); v = torch.cat(V_); n2 = torch.cat(N2_); F = torch.cat(F_); phi = torch.cat(PHI_)
EF = torch.cat(EF_); ET = torch.cat(ET_)
ok = m.sum(1) >= 6
g, m, v, n2, F, phi, EF, ET = g[ok], m[ok], v[ok], n2[ok], F[ok], phi[ok], EF[ok], ET[ok]
nz = nrm[samp][ok][:, 2].abs()
cat = {"全部": torch.ones_like(nz, dtype=torch.bool), "躺平 |n_z|>0.8": nz > 0.8, "立面 |n_z|<0.3": nz < 0.3}
one = torch.ones_like(g)
var, _ = lsq(one[..., None], g, m)
print(f"\n=== A1：最終版取樣 {int(ok.sum()):,} 顆（不透明度 > 0.5、看得到的方向 >= 6；看得到的方向中位 {float(m.sum(1).float().median()):.0f}）===", flush=True)
print(f"  視角項能量裡無彩（白色秩 1）的比例：{100 * float(ET.sum() / EF.sum().clamp_min(1e-20)):.1f}%"
      f"｜每顆無彩視角項 RMS 中位 {255 * float((var / m.sum(1)).sqrt().median()):.2f}／255", flush=True)
rms = (var / m.sum(1)).sqrt()
print("  （B）無彩視角項 RMS < 1/255 的顆粒 " + f"{100 * float((rms < 1 / 255).float().mean()):.1f}%、< 2/255 {100 * float((rms < 2 / 255).float().mean()):.1f}%、"
      f"< 4/255 {100 * float((rms < 4 / 255).float().mean()):.1f}%｜這些顆粒佔無彩視角能量 "
      f"{100 * float(var[rms < 1 / 255].sum() / var.sum()):.2f}% / {100 * float(var[rms < 2 / 255].sum() / var.sum()):.2f}% / {100 * float(var[rms < 4 / 255].sum() / var.sum()):.2f}%", flush=True)


def report(name, res, npar):
    s = "  " + f"{name:<34}（每顆 {npar} 個）解釋的無彩視角能量："
    s += "｜".join(f"{k} {100 * (1 - float(res[c].sum() / var[c].sum().clamp_min(1e-20))):.1f}%" for k, c in cat.items())
    print(s, flush=True)


for k in (1, 2, 3, Ub.shape[1]):
    r, _ = lsq(torch.cat([one[..., None], phi[..., :k]], -1), g, m)
    report(f"白色可觀測基底前 {k} 維（＋常數）", r, k)
rF, _ = lsq(torch.stack([one, F], -1), g, m)
report("法向 Schlick 菲涅耳（＋常數）", rF, 1)
L = fib_sphere(512); ALS = (1.0, 4.0, 16.0, 64.0)
best = {"S": (None, None, float("inf")), "FS": (None, None, float("inf"))}
for al in ALS:
    for li in range(L.shape[0]):
        S = sunS(v, n2, L[li], al)
        r1, _ = lsq(torch.stack([one, S], -1), g, m); t1 = float(r1.sum())
        r2, _ = lsq(torch.stack([one, F, S], -1), g, m); t2 = float(r2.sum())
        if t1 < best["S"][2]:
            best["S"] = (li, al, t1)
        if t2 < best["FS"][2]:
            best["FS"] = (li, al, t2)
for key, lab, npar in (("S", "全域太陽高光", 1), ("FS", "法向菲涅耳＋全域太陽高光", 2)):
    li, al, _ = best[key]
    S = sunS(v, n2, L[li], al)
    cols = [one, S] if key == "S" else [one, F, S]
    r, _ = lsq(torch.stack(cols, -1), g, m)
    report(f"{lab}（l={tuple(round(float(x), 2) for x in L[li])}, α={al:g}）", r, npar)
li_best, al_best = best["FS"][0], best["FS"][1]
l_best = L[li_best]
# 太陽方向的敏感度：最佳 α 下，最好／中位／最差的 l
ts = []
for li in range(L.shape[0]):
    r, _ = lsq(torch.stack([one, F, sunS(v, n2, L[li], al_best)], -1), g, m); ts.append(1 - float(r.sum() / var.sum()))
ts = torch.tensor(ts)
print(f"  （法向＋太陽，α={al_best:g}）512 個太陽方向的解釋比例：最好 {100 * float(ts.max()):.1f}%、中位 {100 * float(ts.median()):.1f}%、最差 {100 * float(ts.min()):.1f}%", flush=True)
del g, m, v, n2, F, phi, G_, M_, V_, N2_, F_, PHI_
torch.cuda.empty_cache()

# ---- A2：全部顆粒擬合，換掉後渲染 test
del cand, samp, one
torch.cuda.empty_cache()
print(f"  （顯存已配置 {torch.cuda.memory_allocated() / 2**30:.1f} GiB）", flush=True)
print(f"\n=== A2：全部 {N:,} 顆擬合（法向＋太陽 l={tuple(round(float(x), 2) for x in l_best)} α={al_best:g}；白色基底前 2 維），換掉後評 test ===", flush=True)
bA = torch.zeros(N, 3, device=dev); bW = torch.zeros(N, 3, device=dev); RMS = torch.zeros(N, device=dev)
nfit = 0
for s0 in range(0, N, a.chunk):
    idx = torch.arange(s0, min(N, s0 + a.chunk), device=dev)
    d, m = dirs_for(idx)
    f, phi, v, n2, F = feats(idx, d)
    g = f.mean(-1); one = torch.ones_like(g)
    okk = m.sum(1) >= 3
    vr, _ = lsq(one[..., None], g, m)
    RMS[idx] = torch.where(okk, (vr / m.sum(1).clamp_min(1)).sqrt(), torch.zeros_like(vr))
    _, b1 = lsq(torch.stack([one, F, sunS(v, n2, l_best, al_best)], -1), g, m)
    _, b2 = lsq(torch.cat([one[..., None], phi[..., :2]], -1), g, m)
    bA[idx] = torch.where(okk[:, None], b1, torch.zeros_like(b1)); bW[idx] = torch.where(okk[:, None], b2, torch.zeros_like(b2))
    nfit += int(okk.sum())
print(f"  擬合得到的顆粒 {nfit:,}／{N:,}（看得到的方向 < 3 的不放視角項）", flush=True)

names, tcams = eot.load_test_cameras(a.test_dir, 1.2)
sel = list(range(0, len(names), a.stride))
lp = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
bg = torch.zeros(3, device=dev)
base = SH[:, 0, :] * C0 + 0.5
variants = ["原樣（光柵器算 SH）", "原樣（Python 算顏色，自檢）", "白色秩 1（8 維基底）", "白色秩 1＋RMS<1/255 拿掉", "白色秩 1＋RMS<2/255 拿掉",
            "法向菲涅耳＋全域太陽（每顆 2＋1）", "白色基底前 2 維（每顆 2＋1）", "只留 DC"]
acc = {k: ([], [], []) for k in variants}
_orig_gci = renderer._get_color_inputs
for i in sel:
    cam = tcams[i].to_device(dev)
    C = cam.camera_center.float()
    d = X - C[None]; d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    B = eval_sh_basis16(d)
    f = torch.einsum("nj,njc->nc", B[:, 1:], SH[:, 1:, :])
    gw = f.mean(-1, keepdim=True)
    v = -d; nd = (nrm * v).sum(-1); n2 = nrm * torch.where(nd >= 0, 1.0, -1.0)[:, None]
    F = (1 - nd.abs()).clamp(0, 1) ** 5
    S = sunS(v, n2, l_best, al_best)
    phi2 = B[:, 1:] @ Ub[:, :2]
    cols = {"原樣（Python 算顏色，自檢）": base + f,
            "白色秩 1（8 維基底）": base + gw,
            "白色秩 1＋RMS<1/255 拿掉": base + gw * (RMS >= 1 / 255)[:, None],
            "白色秩 1＋RMS<2/255 拿掉": base + gw * (RMS >= 2 / 255)[:, None],
            "法向菲涅耳＋全域太陽（每顆 2＋1）": base + (bA[:, 0] + bA[:, 1] * F + bA[:, 2] * S)[:, None],
            "白色基底前 2 維（每顆 2＋1）": base + (bW[:, 0] + (bW[:, 1:] * phi2).sum(-1))[:, None],
            "只留 DC": base}
    pil = Image.open(os.path.join(a.test_dir, "images_1.2", names[i])).convert("RGB")
    W, H = int(cam.width), int(cam.height)
    if pil.size != (W, H):
        pil = pil.resize((W, H), Image.LANCZOS)
    gt = torch.from_numpy(np.array(pil, np.uint8)).permute(2, 0, 1).to(dev).float() / 255.
    for k in variants:
        with torch.no_grad():
            if k == variants[0]:
                renderer._get_color_inputs = _orig_gci
            else:
                cc = cols[k].clamp_min(0).contiguous()
                renderer._get_color_inputs = (lambda pc, vc, rt=False, _c=cc: (None, _c))
            out = renderer(cam, model, bg_color=bg)["render"].clamp(0, 1)
        acc[k][0].append(float(-10 * torch.log10(((out - gt) ** 2).mean().clamp_min(1e-12))))
        acc[k][1].append(float(ssim_fn(out, gt))); acc[k][2].append(float(lp(out[None], gt[None])))
    del B, f, cols
renderer._get_color_inputs = _orig_gci
print(f"  MatrixCity test 每 {a.stride} 幀取一（{len(sel)} 幀）；基準＝第一列原值，其他列寫差", flush=True)
p0, s0_, l0 = (np.mean(acc[variants[0]][j]) for j in range(3))
for k in variants:
    p, s_, l_ = (np.mean(acc[k][j]) for j in range(3))
    if k == variants[0]:
        print(f"  {k:<30} PSNR {p:.3f}  SSIM {s_:.4f}  LPIPS {l_:.4f}", flush=True)
    else:
        print(f"  {k:<30} PSNR {p - p0:+.3f}  SSIM {s_ - s0_:+.4f}  LPIPS {l_ - l0:+.4f}", flush=True)
print("DONE", flush=True)
