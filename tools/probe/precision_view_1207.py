"""12-07 PPT 結果投影片 B 組「表面幾何」：把 F1 評測（tools/eval_tnt）輸出的精確度點雲（網格表面取樣點，顏色＝到 MatrixCity 真實點雲的距離，
hot_r 色表、0～3τ）從同一個測試視角投影成圖：法向做灰階光影；離真實表面 > τ（F1 門檻，6.45e-3 場景單位≈0.65 m）的點標橘紅。
= F1 精確度 P 的逐點樣子（我們 P .608、CityGS .477）。只用 CPU。
用法（lab）：python tools/probe/precision_view_1207.py --ply ours=outputs/lab/geom_f1/fs1207_final/evaluation/Block_all_ds.precision.ply \
  --ply citygs=outputs/lab/geom_f1/official/evaluation/Block_all_ds.precision.ply --views 0534 0412 --out logs/prec1207"""
import argparse, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from eval_official_test import load_test_cameras

ap = argparse.ArgumentParser()
ap.add_argument("--ply", action="append", required=True); ap.add_argument("--views", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2"); ap.add_argument("--down_sample", type=float, default=1.2)
ap.add_argument("--splat", type=int, default=2); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
names, cams = load_test_cameras(a.test_dir, a.down_sample)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
lut = (plt.get_cmap("hot_r")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)   # 同 eval_tnt write_color_distances
L = np.array([0.35, -0.45, 0.82]); L /= np.linalg.norm(L)

from plyfile import PlyData
for spec in a.ply:
    tag, path = spec.split("=", 1)
    v = PlyData.read(path)["vertex"]
    P = np.stack([v["x"], v["y"], v["z"]], 1); N = np.stack([v["nx"], v["ny"], v["nz"]], 1).astype(np.float32)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.int64); del v
    code = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]; uc, inv = np.unique(code, return_inverse=True)
    ucol = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1).astype(np.float32)
    frac = (np.argmin(((ucol[:, None, :] - lut[None]) ** 2).sum(-1), 1) / 255.0)[inv]      # 距離 / 3τ
    off = frac > 1 / 3                                                                      # 離真實表面 > τ
    print(f"[{tag}] {len(P):,} 點；> τ 的 {100 * off.mean():.1f}%（全場景，應≈1−P）", flush=True)
    for vn in a.views:
        i = names.index(vn + ".png"); R = cams.R[i].numpy().astype(np.float64); T = cams.T[i].numpy().astype(np.float64)
        fx, fy, cx, cy = (float(cams.fx[i]), float(cams.fy[i]), float(cams.cx[i]), float(cams.cy[i])); W, H = int(cams.width[i]), int(cams.height[i])
        Xc = P @ R.T + T; z = Xc[:, 2]; ok = z > 1e-3
        u = np.round(fx * Xc[ok, 0] / z[ok] + cx).astype(np.int64); w = np.round(fy * Xc[ok, 1] / z[ok] + cy).astype(np.int64)
        idx = np.nonzero(ok)[0]; inb = (u >= -a.splat) & (u < W + a.splat) & (w >= -a.splat) & (w < H + a.splat)
        u, w, idx, zz = u[inb], w[inb], idx[inb], z[ok][inb]
        cam_c = -R.T @ T; n = N[idx]; vdir = cam_c[None] - P[idx]; n = np.where(((n * vdir).sum(1) < 0)[:, None], -n, n)   # 法向朝向相機
        sh = 0.35 + 0.65 * np.clip(n @ L, 0, 1)
        col = np.where(off[idx][:, None], np.stack([217 * sh, 72 * sh, 28 * sh], 1), np.stack([238 * sh, 240 * sh, 244 * sh], 1))
        img = np.full((H, W, 3), 255, np.float32); zb = np.full((H, W), np.inf); offimg = np.zeros((H, W), bool); hit = np.zeros((H, W), bool)
        order = np.argsort(-zz)                                                   # 遠到近寫入 => 最後寫的（最近）留下
        for du in range(a.splat):
            for dv in range(a.splat):
                uu, ww = u[order] + du, w[order] + dv; m = (uu >= 0) & (uu < W) & (ww >= 0) & (ww < H)
                img[ww[m], uu[m]] = col[order][m]; offimg[ww[m], uu[m]] = off[idx][order][m]; hit[ww[m], uu[m]] = True
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(f"{a.out}/{vn}_{tag}_prec.png")
        print(f"  {vn}：畫面內看得到的表面像素中 > τ 的 {100 * offimg[hit].mean():.1f}%", flush=True)
print("ALL DONE", flush=True)
