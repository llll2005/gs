#!/usr/bin/env python
"""★ 12-05 解析海面上限 vs 第 10 步寫的逐張檔（sea_object_v9/cap_b<b>/）逐像素比對。CPU；cwd＝repo 根；只讀。
兩種相機：
  A＝COLMAP float64 位姿＋原解析度內參（和 make_sea_object.py 一樣）=> 檢查算式本身是不是同一套
  B＝float32 位姿＋內參 /1.2（訓練相機的存法）=> 訓練時實際會看到的差異
深度先驗＝校正逆深度 x 可靠（斜率級 <= 1、大小級 <= 3），同 dataparser load_depth。
用法：python tools/check_sea_cap_analytic.py data/matrix_city/aerial/train/block_all --block 1 --n 40
"""
import argparse, os, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from internal.utils.colmap import read_cameras_binary, qvec2rotmat
from internal.utils.sea_cap_analytic import SeaCapAnalytic
from prep_cache import read_images_fast

ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("--block", type=int, default=1); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--obj", default="sea_object_v9"); ap.add_argument("--part", default="partition/partitions-dim_4_4_visibility_0.08")
ap.add_argument("--down", type=float, default=1.2)
a = ap.parse_args()
D, b = a.dataset, a.block
an = SeaCapAnalytic(os.path.join(D, a.obj, f"block_{b}.npz"))
CD = os.path.join(D, a.obj, f"cap_b{b}")
cams = read_cameras_binary(os.path.join(D, "sparse/0/cameras.bin")); imgs = read_images_fast(os.path.join(D, "sparse/0/images.bin"))
by_name = {v.name: v for v in imgs.values()}
names = [l.strip() for l in open(os.path.join(D, a.part, "%03d_%03d.txt" % (b % 4, b // 4))) if l.strip() in by_name]
names = [nm for nm in names if os.path.exists(os.path.join(CD, nm + ".npy"))]
rng = np.random.default_rng(0)
samp = [names[i] for i in sorted(rng.choice(len(names), min(a.n, len(names)), replace=False))]
tot = {"A": [0, 0, 0, 0.0], "B": [0, 0, 0, 0.0]}      # [像素, 種類不同, 兩邊都是海面, 逆深度最大相對差]
nwide = 0
for nm in samp:
    im = by_name[nm]; cm = cams[im.camera_id]
    fx = cm.params[0]; fy = cm.params[1] if len(cm.params) > 3 else fx
    cx, cy = (cm.params[2], cm.params[3]) if len(cm.params) > 3 else (cm.params[1], cm.params[2])
    R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, np.float64)
    tri = np.load(os.path.join(D, "estimated_depths_tri", nm + ".npy")).squeeze()
    rl = np.load(os.path.join(D, "estimated_depths_tri_rel", nm + ".npy"))
    ok = ((rl & 7) <= 1) & ((rl >> 3) <= 3)
    inv = torch.from_numpy(np.where(ok, tri, 0.0).astype(np.float32))
    f_inv = np.load(os.path.join(CD, nm + ".npy")).astype(np.float16)
    f_k = np.array(Image.open(os.path.join(CD, nm + "_k.png"))).astype(np.uint8)
    nwide += int((f_k == 2).sum())
    for tag, args in (("A", (R, t, fx, fy, cx, cy, cm.width, cm.height)),
                      ("B", (torch.tensor(R, dtype=torch.float32), torch.tensor(t, dtype=torch.float32),
                             fx / a.down, fy / a.down, cx / a.down, cy / a.down, round(cm.width / a.down), round(cm.height / a.down)))):
        pinv, kd = an.compute(*args, inv)
        pinv, kd = pinv.numpy(), kd.numpy()
        both = (kd == 2) & (f_k == 2)
        T = tot[tag]
        T[0] += kd.size; T[1] += int((kd != f_k).sum()); T[2] += int(both.sum())
        if both.any():
            rd = np.abs(pinv[both].astype(np.float64) / f_inv[both].astype(np.float64) - 1)
            T[3] = max(T[3], float(rd.max()))
print(f"b{b}｜抽 {len(samp)} 張（共 {len(names)} 張有檔）｜原本的海面像素佔 {100 * nwide / max(tot['A'][0], 1):.2f}%")
for tag, T in tot.items():
    print(f"  相機 {tag}：種類不同 {T[1]:,} 像素（{100 * T[1] / max(T[0], 1):.4f}%）｜兩邊都是海面的像素 {T[2]:,}，逆深度最大相對差 {T[3]:.2e}")
print("DONE check_sea_cap_analytic")
