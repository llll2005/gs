"""11-29 移除影響 R 的光柵器累加器（removal_acc）正確性檢查（本機 GPU、不訓練）。
一個 lean 訓練步（forward 累加 V/C、backward 累加 R），loss＝Σ W·render（W 隨機、處處非 0 => backward 每個像素都處理）。
對 R 最大的 K 顆與隨機 K 顆：把它的 opacity 設成 0 重新渲染，Σ_p |render_without − render_with|^2 就是精確的 R（同一個視角）。
另外比「關掉累加器」時的渲染與梯度是否逐位元相同。
用法：python tools/probe/check_removal_acc_1129.py [--ckpt ...] [--keep 0.3]
"""
import argparse
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/view_block_1_texref1129/checkpoints/view_block_1_texref1129.ckpt")
ap.add_argument("--block", type=int, default=1)
ap.add_argument("--keep", type=float, default=0.3)
ap.add_argument("--K", type=int, default=20)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
import eval_official_test as eot

dev = torch.device("cuda")
torch.manual_seed(0)
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=False, pre_activate=False)
for f in ("absgrad_gate", "record_reduce", "tile_cull"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
for f in ("lean_train", "bwd_sat_skip", "bwd_reduce", "bwd_pair_bit", "bwd_pair_bit_warp", "skip_box", "inv_homog", "exact_strip_cull", "trim_running_vc", "trim_running_warp"):
    if hasattr(renderer, f):
        setattr(renderer, f, True)
with torch.no_grad():
    km = torch.rand(model.n_gaussians, device=dev) < a.keep
    for k in list(model.gaussians.keys()):
        model.gaussians[k] = nn.Parameter(model.gaussians[k].data[km].clone())
N = model.n_gaussians
names_t, cams = eot.load_test_cameras("data/matrix_city/aerial/test/block_all_test_official2", 1.2)
lo, hi, _ = eot.block_bounds("data/matrix_city/aerial/train/block_all", a.block, [4, 4])
cen = np.array([(-cams.R[i].numpy().T @ cams.T[i].numpy()) for i in range(len(names_t))])
cand = [i for i in range(len(names_t)) if np.all(cen[i] >= lo) and np.all(cen[i] <= hi)]
best, ci = -1, 0
with torch.no_grad():
    for i in range(0, len(names_t), 7):                 # 挑看到最多顆粒的那一幀
        nv = int((renderer(cams[i].to_device(dev), model, bg_color=torch.zeros(3, device=dev))["radii"] > 0).sum())
        if nv > best:
            best, ci = nv, i
cam = cams[ci].to_device(dev)
print(f"[相機] test 幀 {names_t[ci]}，畫面內 {best:,} 顆", flush=True)
bg = torch.rand(3, device=dev)                     # 非 0 背景 => 檢查 dC/dalpha 的背景項
print(f"[模型] N={N:,}｜背景 {bg.tolist()}", flush=True)
W = None


def step(score):
    global W
    renderer.trim_running_score = score
    renderer._acc_stop = False
    if hasattr(model, "_trim_state"):
        del model._trim_state
    for p in model.gaussians.values():
        p.grad = None
    img = renderer(cam, model, bg_color=bg, _lean=True)["render"]
    if W is None:
        W = torch.randn_like(img)
    (img * W).sum().backward()
    _R = getattr(model, '_trim_state', {}).get('R')
    print(f'  [step {score}] R>0 {int((_R > 0).sum()) if _R is not None else None}', flush=True)
    g = {k: v.grad.detach().clone() for k, v in model.gaussians.items() if v.grad is not None}
    return img.detach().clone(), g, getattr(model, "_trim_state", {}).get("R")


I0, G0, _ = step("vc")
I1, G1, R = step("rc")
print(f"[逐位元] 開累加器 vs 不開：render 最大差 {float((I0 - I1).abs().max()):.3e}｜" +
      "、".join(f"{k} 梯度最大差 {float((G0[k] - G1[k]).abs().max()):.2e}" for k in ("means", "opacities", "scales") if k in G0), flush=True)
assert R is not None, "沒有 R"
print(f"[R] 有值 {int((R > 0).sum()):,} 顆，總和 {float(R.sum()):.4g}", flush=True)
with torch.no_grad():
    full = renderer(cam, model, bg_color=bg)["render"]
    print(f"[基準] 完整路徑 vs lean 渲染最大差 {float((full - I1).abs().max()):.3e}", flush=True)
    top = torch.topk(R, a.K).indices.tolist()
    nz = torch.nonzero(R > 0).reshape(-1)
    rnd = nz[torch.randperm(nz.numel(), device=dev)[:a.K]].tolist()
    for lab, ids in (("R 最大", top), ("隨機（R>0）", rnd)):
        rel = []
        for i in ids:
            o0 = model.gaussians["opacities"].data[i].clone()
            model.gaussians["opacities"].data[i] = -40.0
            wo = renderer(cam, model, bg_color=bg)["render"]
            model.gaussians["opacities"].data[i] = o0
            ex = float(((wo - full) ** 2).sum())
            rel.append(abs(float(R[i]) - ex) / max(ex, 1e-12))
        rel = np.array(rel)
        print(f"  {lab}：累加 R 對精確 Σ|δ|² 的相對差 中位 {np.median(rel):.2e}、最大 {rel.max():.2e}", flush=True)
print("DONE")
