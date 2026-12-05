"""12-06 使用者貼的建議：b2／b3／b4 還剩幾百顆「高出海面 6～11 m」的顆粒，先看它們是碼頭／船／防波堤（真的東西）還是浮塊。
選顆粒的規則和 sea_opacity_nosfm_1106.py 一樣（塊內、海面格、高於海平面 5 m、o > 0.02、扣高樓格），
再用 2 m 格把它們連成一團一團，挑面積最大的幾團，各找兩台最近、方向不同的訓練相機，把 GT 影像裁一塊、畫上顆粒投影的位置。
只讀、CPU。用法：python tools/probe/sea_residual_view_1206.py <ckpt> --block 3 --out logs/sea_resid_b3.png [--topk 8]"""
import argparse, sys, os
import numpy as np, torch
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter, label
from PIL import Image, ImageDraw
sys.path.insert(0, ".")
from internal.utils.colmap import read_points3D_binary, read_images_binary, read_cameras_binary, qvec2rotmat
from internal.utils.citygs_partitioning_utils import PartitionCoordinates, CityGSPartitioning

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("--block", type=int, default=3); ap.add_argument("--out", required=True)
ap.add_argument("--topk", type=int, default=8); ap.add_argument("--data", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--tile", type=int, default=400)
a = ap.parse_args(); D = a.data; B = a.block

# ---- 選顆粒（同 sea_opacity_nosfm_1106.py）----
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
pc = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
bb0 = pc.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
Rt = p["extra_data"]["rotation_transform"][:3, :3].double()
inb = lambda x, bb: CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=bb, coordinates=(torch.from_numpy(x).double() @ Rt.T)[:, :2])[B].numpy()
pts = read_points3D_binary(f"{D}/sparse/0/points3D.bin")
P = np.stack([q.xyz for q in pts.values()]); ERR = np.array([q.error for q in pts.values()]); TRK = np.array([len(q.image_ids) for q in pts.values()]); del pts
gd = (TRK >= 3) & (ERR < 1.5)
zg = P[gd, 2]; e = np.arange(-0.10, 0.0501, 0.001); h, _ = np.histogram(zg, bins=e); hs = np.convolve(h, np.ones(5) / 5, mode="same")
pk = [i for i in range(2, len(hs) - 2) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] >= 0.02 * hs.max()]
ZS = e[pk[0]] + 0.0005
S = P[gd]; tree = cKDTree(S)
def cellmed(cell):
    o0 = np.floor(S[:, :2].min(0) / cell).astype(int) - 2
    ci = np.floor(S[:, :2] / cell).astype(int) - o0; shp = tuple(ci.max(0) + 3)
    cid = ci[:, 0] * shp[1] + ci[:, 1]; o = np.lexsort((S[:, 2], cid)); u, f, c = np.unique(cid[o], return_index=True, return_counts=True)
    med = np.full(shp[0] * shp[1], np.nan); med[u] = S[o, 2][f + c // 2]
    return o0, shp, med.reshape(shp)
def look(x, cell, o0, shp, grid):
    ci = np.floor(x[:, :2] / cell).astype(int) - o0
    ok = (ci[:, 0] >= 0) & (ci[:, 0] < shp[0]) & (ci[:, 1] >= 0) & (ci[:, 1] < shp[1])
    r = np.full(len(x), np.nan); r[ok] = grid[ci[ok, 0], ci[ok, 1]]; return r
G4 = cellmed(0.04); _o0, _shp, _med = G4
NOSFM = (~(maximum_filter(np.isfinite(_med).astype(np.uint8), size=3) > 0)).astype(float)
o10 = np.floor(S[:, :2].min(0) / 0.1).astype(int) - 2; ci10 = np.floor(S[:, :2] / 0.1).astype(int) - o10
shp10 = tuple(ci10.max(0) + 3); top = np.full(shp10, -1e9); np.maximum.at(top, (ci10[:, 0], ci10[:, 1]), S[:, 2])
TALL = maximum_filter((top > 1.0).astype(np.uint8), size=3).astype(float)

sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
m = sd["gaussian_model.gaussians.means"].double().numpy(); o = torch.sigmoid(sd["gaussian_model.gaussians.opacities"].float()).reshape(-1).numpy()
sc = torch.exp(sd["gaussian_model.gaussians.scales"].float()).numpy(); del sd
sm = look(m, 0.04, *G4); nos = look(m, 0.04, _o0, _shp, NOSFM) > 0; tl = look(m, 0.1, o10, shp10, TALL) > 0
sel = inb(m, bb0) & ~tl & ((np.isfinite(sm) & (np.abs(sm - ZS) < 0.01)) | nos) & (m[:, 2] > ZS + 0.05) & (o > 0.02)
ms, os_, ss = m[sel], o[sel], sc[sel]
area = os_ * 2 * np.pi * ss[:, 0] * ss[:, 1] * 1e4          # m²
hgt = (ms[:, 2] - ZS) * 100; dS = tree.query(ms, k=1)[0] * 100
print(f"b{B}｜海平面估 {ZS * 100:.1f} m｜選到 {sel.sum():,} 顆、Σo·面積 {area.sum():,.0f} m²（同 sea_opacity_nosfm_1106 的「塊內」列）")

# ---- 用 2 m 格連成團 ----
cell = 0.02
g0 = np.floor(ms[:, :2].min(0) / cell).astype(int) - 1; gi = np.floor(ms[:, :2] / cell).astype(int) - g0
occ = np.zeros(tuple(gi.max(0) + 2), np.uint8); occ[gi[:, 0], gi[:, 1]] = 1
lab, nl = label(occ, structure=np.ones((3, 3))); gid = lab[gi[:, 0], gi[:, 1]]
groups = []
for k in range(1, nl + 1):
    s_ = gid == k
    groups.append(dict(k=k, idx=np.where(s_)[0], n=int(s_.sum()), area=float(area[s_].sum()), h50=float(np.median(hgt[s_])),
                       hmax=float(hgt[s_].max()), d50=float(np.median(dS[s_])), c=(ms[s_] * os_[s_, None]).sum(0) / os_[s_].sum(),
                       span=float(np.ptp(ms[s_, :2], 0).max() * 100) if s_.sum() > 1 else 0.0))
groups.sort(key=lambda g: -g["area"])
tot = area.sum()
print(f"共 {nl} 團；面積前 {a.topk} 團佔 {sum(g['area'] for g in groups[:a.topk]) / max(tot, 1e-9) * 100:.0f}%")
print(f"{'團':>3}{'顆數':>6}{'Σo·面積m²':>11}{'佔%':>6}{'高度中位m':>10}{'最高m':>8}{'離SfM中位m':>11}{'橫跨m':>8}")
for j, g in enumerate(groups[:max(a.topk, 15)]):
    print(f"{j + 1:>3}{g['n']:>6}{g['area']:>11,.0f}{g['area'] / tot * 100:>6.1f}{g['h50']:>10.1f}{g['hmax']:>8.1f}{g['d50']:>11.1f}{g['span']:>8.1f}")

# ---- 相機 ----
cams = read_cameras_binary(f"{D}/sparse/0/cameras.bin"); ims = read_images_binary(f"{D}/sparse/0/images.bin")
CAM = []
for im in ims.values():
    c = cams[im.camera_id]; R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec)
    if c.model in ("PINHOLE",): fx, fy, cx, cy = c.params[:4]
    elif c.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"): fx = fy = c.params[0]; cx, cy = c.params[1:3]
    else: fx, fy, cx, cy = c.params[:4]
    CAM.append((im.name, R, t, fx, fy, cx, cy, c.width, c.height, -R.T @ t))
def proj(X, cm):
    _, R, t, fx, fy, cx, cy, W, H, _ = cm; Xc = X @ R.T + t
    z = Xc[:, 2]; return np.stack([fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy], 1), z
def pick_views(c, nview=2, margin=150):
    cand = []
    for cm in CAM:
        uv, z = proj(c[None], cm)
        if z[0] <= 0: continue
        if not (margin < uv[0, 0] < cm[7] - margin and margin < uv[0, 1] < cm[8] - margin): continue
        cand.append((np.linalg.norm(cm[9] - c), cm))
    cand.sort(key=lambda x: x[0]); out = []
    for d, cm in cand:
        v = cm[9] - c; v = v / np.linalg.norm(v)
        if all(np.dot(v, (o_[9] - c) / np.linalg.norm(o_[9] - c)) < np.cos(np.radians(30)) for o_ in out): out.append(cm)
        if len(out) == nview: break
    return out

T = a.tile; K = min(a.topk, len(groups)); sheet = Image.new("RGB", (4 * T, ((K + 1) // 2) * T), (40, 40, 40))
for j, g in enumerate(groups[:K]):
    for v, cm in enumerate(pick_views(g["c"])):
        img = Image.open(f"{D}/input/{cm[0]}").convert("RGB"); sx = img.width / cm[7]; sy = img.height / cm[8]
        uv, z = proj(ms[g["idx"]], cm); uc, zc = proj(g["c"][None], cm)
        half = int(T * 0.75); x0 = int(np.clip(uc[0, 0] * sx - half, 0, img.width - 2 * half)); y0 = int(np.clip(uc[0, 1] * sy - half, 0, img.height - 2 * half))
        crop = img.crop((x0, y0, x0 + 2 * half, y0 + 2 * half)); dr = ImageDraw.Draw(crop)
        for (u_, w_), zz, s_ in zip(uv, z, ss[g["idx"]]):
            if zz <= 0: continue
            r = float(np.clip(cm[3] * sx * 3 * s_.max() / zz, 3, 25)); X_ = u_ * sx - x0; Y_ = w_ * sy - y0
            dr.ellipse((X_ - r, Y_ - r, X_ + r, Y_ + r), outline=(255, 40, 40), width=1)
        crop = crop.resize((T, T)); dr = ImageDraw.Draw(crop)
        dr.rectangle((0, 0, T, 30), fill=(0, 0, 0))
        dr.text((4, 2), f"#{j + 1} n={g['n']} A={g['area']:.0f}m2 ({g['area'] / tot * 100:.0f}%)", fill=(255, 255, 0))
        dr.text((4, 15), f"h50={g['h50']:.1f}m hmax={g['hmax']:.0f}m view {cm[0]} d={np.linalg.norm(cm[9] - g['c']) * 100:.0f}m", fill=(255, 255, 0))
        sheet.paste(crop, ((j % 2) * 2 * T + v * T, (j // 2) * T))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); sheet.save(a.out); print(f"[圖] {a.out}（每列兩團、每團兩個視角；紅圈＝顆粒投影位置，圈大小≈3 倍尺度）")
