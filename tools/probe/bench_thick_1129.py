"""11-29 固定厚度的開銷拆解（本機 GPU、不訓練）：lean 訓練步（forward＋backward）的時間與配對數，厚度關／開。
用法：python tools/probe/bench_thick_1129.py [--ckpt ...] [--keep 0.45] [--scale 0.5] [--ratio 0.3]
"""
import argparse
import dataclasses
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/view_block_4_texref1129/checkpoints/view_block_4_texref1129.ckpt")
ap.add_argument("--keep", type=float, default=0.45)
ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0])
ap.add_argument("--ratio", type=float, default=0.3)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
import eval_official_test as eot

dev = torch.device("cuda")
torch.manual_seed(0)
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=False, pre_activate=False)
for f in ("absgrad_gate", "tile_cull", "trim_running_vc"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
for f in ("lean_train", "bwd_sat_skip", "bwd_reduce", "bwd_pair_bit", "bwd_pair_bit_warp", "skip_box", "inv_homog", "exact_strip_cull", "record_reduce"):
    if hasattr(renderer, f):
        setattr(renderer, f, True)
with torch.no_grad():
    km = torch.rand(model.n_gaussians, device=dev) < a.keep
    for k in list(model.gaussians.keys()):
        model.gaussians[k] = nn.Parameter(model.gaussians[k].data[km].clone())
names, cams = eot.load_test_cameras("data/matrix_city/aerial/test/block_all_test_official2", 1.2)
best, ci = -1, 0
with torch.no_grad():
    for i in range(0, len(names), 7):
        nv = int((renderer(cams[i].to_device(dev), model, bg_color=torch.zeros(3, device=dev))["radii"] > 0).sum())
        if nv > best:
            best, ci = nv, i
bg = torch.zeros(3, device=dev)
print(f"[模型] N={model.n_gaussians:,}｜相機 {names[ci]} 畫面內 {best:,}", flush=True)


def scaled(cam, s):
    W, H = int(cam.width), int(cam.height)
    w, h = max(16, int(round(W * s))), max(16, int(round(H * s)))
    return dataclasses.replace(cam, width=torch.tensor(w, dtype=cam.width.dtype, device=cam.width.device),
                               height=torch.tensor(h, dtype=cam.height.dtype, device=cam.height.device),
                               fx=cam.fx * w / W, fy=cam.fy * h / H, cx=cam.cx * w / W, cy=cam.cy * h / H)


for s in a.scales:
    cam = scaled(cams[ci].to_device(dev), s)
    for lab, r in (("厚度關", 0.0), (f"厚度 {a.ratio}", a.ratio)):
        renderer.surf_thick_ratio = r
        with torch.no_grad():
            _, cn = renderer(cam, model, bg_color=bg, record_transmittance=True, record_coverage=True)
        pairs = float(cn.double().sum())
        ts = []
        for it in range(a.iters + 3):
            for p in model.gaussians.values():
                p.grad = None
            torch.cuda.synchronize(); t0 = time.perf_counter()
            img = renderer(cam, model, bg_color=bg, _lean=True)["render"]
            img.sum().backward()
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        print(f"  x{s:g} {lab:<8} 配對（評估的像素）{pairs / 1e6:7.2f} M｜lean 一步 forward＋backward 中位 {np.median(ts[3:]):6.2f} ms", flush=True)
renderer.surf_thick_ratio = 0.0
print("DONE")
