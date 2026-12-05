"""★ 12-05 每條光線的有效貢獻層數（使用者要給 Gemini 的「只有一層左右 2DGS」現況）。CPU；cwd＝repo 根；只讀。
照光柵器的混合規則在 CPU 重算抽樣像素：依中心深度排序（同光柵器的排序鍵）；射線打面元平面 => (u, v)；rho＝min(u²+v², 2·離投影中心的像素距離²)
（2DGS 的低通濾波）；alpha＝min(0.99, o·exp(−rho/2))，< 1/255 跳過；T 降到 1e-4 以下就停（那一顆不混）。權重 w_i＝T_i·alpha_i。
每個像素量：混到的顆數、權重 > 1% 的顆數、有效層數 N_eff＝(Σw)²／Σw²、最大一顆佔 Σw 的比例、前到後累積到 90% Σw 要幾顆、
權重加權的深度標準差 ÷ 平均深度（殼的相對厚度）。只統計 Σw > 0.5 的像素。
近似：近平面 0.2；外接盒用 3σ 長軸＋2 px；沒有模擬 tile 邊界與精確支撐盒（不影響有幾層在混）。
用法：python tools/probe/ray_layers_1205.py --ckpt 'outputs/lab/fs1130_nol2/blocks/block_1/checkpoints/*.ckpt' --block 1 --views 6 --tiles 120
"""
import argparse, glob, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from internal.utils.colmap import read_cameras_binary, qvec2rotmat
from prep_cache import read_images_fast

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--data", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--block", type=int, default=1); ap.add_argument("--views", type=int, default=6); ap.add_argument("--tiles", type=int, default=120)
ap.add_argument("--down", type=float, default=1.2); ap.add_argument("--part", default="partition/partitions-dim_4_4_visibility_0.08")
a = ap.parse_args()
f = sorted(glob.glob(a.ckpt))[-1]
sd = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]; g = "gaussian_model.gaussians."
mu = sd[g + "means"].double().numpy(); S = np.exp(sd[g + "scales"].double().numpy())
q = sd[g + "rotations"].double().numpy(); q /= np.linalg.norm(q, axis=1, keepdims=True)
op = 1 / (1 + np.exp(-sd[g + "opacities"].double().numpy().reshape(-1)))
w_, x_, y_, z_ = q.T
T1 = np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_), 2 * (x_ * z_ - w_ * y_)], 1)
T2 = np.stack([2 * (x_ * y_ - w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ + w_ * x_)], 1)
NN = np.cross(T1, T2)
print(f"{os.path.basename(os.path.dirname(os.path.dirname(f)))}｜{len(mu):,} 顆", flush=True)
D = a.data
cams = read_cameras_binary(os.path.join(D, "sparse/0/cameras.bin")); imgs = read_images_fast(os.path.join(D, "sparse/0/images.bin"))
by_name = {v.name: v for v in imgs.values()}
names = [l.strip() for l in open(os.path.join(D, a.part, "%03d_%03d.txt" % (a.block % 4, a.block // 4))) if l.strip() in by_name]
pick = [names[i] for i in np.linspace(0, len(names) - 1, a.views).round().astype(int)]
rng = np.random.default_rng(0)
ST = {k: [] for k in ("n", "n1", "neff", "top", "k90", "thick", "layers", "front")}
for nm in pick:
    im = by_name[nm]; cm = cams[im.camera_id]
    fx = cm.params[0] / a.down; fy = (cm.params[1] if len(cm.params) > 3 else cm.params[0]) / a.down
    cx, cy = ((cm.params[2], cm.params[3]) if len(cm.params) > 3 else (cm.params[1], cm.params[2]))
    cx, cy = cx / a.down, cy / a.down; W, H = round(cm.width / a.down), round(cm.height / a.down)
    R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, np.float64); o = -R.T @ t
    Xc = mu @ R.T + t; zc = Xc[:, 2]; sm = S.max(1)
    keep = zc > 0.2
    uc = fx * Xc[:, 0] / np.where(keep, zc, 1) + cx; vc = fy * Xc[:, 1] / np.where(keep, zc, 1) + cy
    rad = 3 * sm * fx / np.maximum(zc - 3 * sm, 0.2) + 2
    keep &= (uc + rad >= 0) & (uc - rad < W) & (vc + rad >= 0) & (vc - rad < H) & (op > 1 / 255)
    idx = np.nonzero(keep)[0]; idx = idx[np.argsort(zc[idx], kind="stable")]       # 光柵器的排序鍵＝中心深度
    U0, U1, V0, V1 = uc[idx] - rad[idx], uc[idx] + rad[idx], vc[idx] - rad[idx], vc[idx] + rad[idx]
    ntx, nty = (W + 15) // 16, (H + 15) // 16
    for tt in rng.choice(ntx * nty, a.tiles, replace=False):
        tx, ty = tt % ntx, tt // ntx; x0, y0 = tx * 16, ty * 16
        c = idx[(U1 >= x0) & (U0 < x0 + 16) & (V1 >= y0) & (V0 < y0 + 16)]
        if len(c) == 0:
            continue
        py, px = np.mgrid[y0:min(y0 + 16, H), x0:min(x0 + 16, W)]; px = px.ravel() + 0.5; py = py.ravel() + 0.5
        dcam = np.stack([(px - cx) / fx, (py - cy) / fy, np.ones_like(px)], 1); dw = dcam @ R       # [P,3]（未正規化，z 分量 1 => 參數＝相機深度）
        nd = dw @ NN[c].T                                                                        # [P,K]
        num = ((mu[c] - o) * NN[c]).sum(1)                                                       # [K]
        s = np.where(np.abs(nd) > 1e-9, num[None] / np.where(np.abs(nd) > 1e-9, nd, 1), -1)
        X = o[None, None] + s[..., None] * dw[:, None]                                           # [P,K,3]
        dd = X - mu[c][None]
        u = (dd * T1[c][None]).sum(-1) / S[c, 0][None]; v = (dd * T2[c][None]).sum(-1) / S[c, 1][None]
        rho2 = 2 * ((px[:, None] - uc[c][None]) ** 2 + (py[:, None] - vc[c][None]) ** 2)
        rho = np.minimum(u * u + v * v, rho2)
        al = np.minimum(0.99, op[c][None] * np.exp(-0.5 * rho))
        al = np.where((s > 0.2) & (al >= 1 / 255), al, 0.0)
        Tin = np.cumprod(1 - al, axis=1); Tex = np.concatenate([np.ones((len(px), 1)), Tin[:, :-1]], 1)
        bl = (al > 0) & (Tin >= 1e-4)
        w = np.where(bl, Tex * al, 0.0); Wt = w.sum(1)
        m = Wt > 0.5
        if not m.any():
            continue
        w, Wt, sz = w[m], Wt[m], s[m]
        ST["n"].append(bl[m].sum(1)); ST["n1"].append((w > 0.01).sum(1))
        ST["neff"].append(Wt ** 2 / (w ** 2).sum(1)); ST["top"].append(w.max(1) / Wt)
        ST["k90"].append(((np.cumsum(w, 1) < 0.9 * Wt[:, None]) & bl[m]).sum(1) + 1)   # 只數有混到的顆粒
        # 沿光線有幾個不同深度的表面：權重 > 1% 的顆粒按交點深度排序，相鄰差 > 1% 深度就算新的一層；另記最前面那一層佔 Σw 的比例
        nl, fr = [], []
        for wi, si, Wi in zip(w, sz, Wt):
            k = wi > 0.01
            zs = si[k]; ws = wi[k]; od = np.argsort(zs); zs, ws = zs[od], ws[od]
            cut = np.nonzero(np.diff(zs) > 0.01 * zs[:-1])[0] if len(zs) > 1 else np.zeros(0, int)
            nl.append(1 + len(cut)); fr.append(ws[: (cut[0] + 1) if len(cut) else len(ws)].sum() / Wi)
        ST["layers"].append(np.array(nl)); ST["front"].append(np.array(fr))
        zb = (w * sz).sum(1) / Wt; ST["thick"].append(np.sqrt((w * (sz - zb[:, None]) ** 2).sum(1) / Wt) / zb)
    print(f"  {nm}：累計 {sum(len(x) for x in ST['n']):,} 個像素", flush=True)
L = {k: np.concatenate(v) for k, v in ST.items()}
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
lab = {"n": "混到的顆數", "n1": "權重>1% 的顆數", "neff": "有效層數 N_eff", "top": "最大一顆佔比", "k90": "累積到 90% 要幾顆", "thick": "殼厚度÷深度", "layers": "不同深度的表面數", "front": "最前面一層佔比"}
print(f"b{a.block}｜{len(pick)} 張 x {a.tiles} 格｜Σw>0.5 的像素 {len(L['n']):,}｜分位數 10／25／50／75／90%")
for k, v in L.items():
    print(f"  {lab[k]:<14} " + "  ".join(f"{np.quantile(v, x):.3g}" for x in qs) + f"｜平均 {v.mean():.3g}")
print(f"  只有 1 個表面的像素 {100 * (L['layers'] == 1).mean():.1f}%、最前面一層佔 > 90% 的像素 {100 * (L['front'] > 0.9).mean():.1f}%")
print(f"  N_eff < 1.5 的像素 {100 * (L['neff'] < 1.5).mean():.1f}%、< 2 {100 * (L['neff'] < 2).mean():.1f}%；最大一顆 > 90% 的像素 {100 * (L['top'] > 0.9).mean():.1f}%")
print("DONE ray_layers")
