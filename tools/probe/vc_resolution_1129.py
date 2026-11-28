"""11-29 第二輪自主研究 方向 1（改）：V/C 在低解析度量，會不會錯剪細節？（不訓練；lab GPU）

前提：trim 每 500 步、到 70% 步數為止；解析度 0～25% 0.35 倍、～50% 0.5 倍、～75% 0.75 倍 => **每一次 trim 都是在低解析度量的 V/C**。
  比像素小的面元：低通濾波把 alpha 壓低、覆蓋數 C（實際評估的像素）卻不跟著縮 => V/C 在低解析度系統性偏低 => 細節在低解析度期被剪。
做法：最終版合併模型、訓練相機每 --stride 台取一台，分別在 0.35／0.5／0.75／1.0 倍解析度累加 V、C；
  (1) 各倍率最低 10% 與全解析度最低 10% 的重疊；被「低解析度剪、全解析度不剪」的那批面元在全解析度的螢幕大小。
  (2) 依各倍率的 V/C 剪最低 10%，評 MatrixCity test 741 幀（全解析度）。
用法（lab，cwd＝gs）：python tools/probe/vc_resolution_1129.py [--stride 4]
"""
import argparse
import dataclasses
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt")
ap.add_argument("--train_dir", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2")
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--scales", type=float, nargs="+", default=[0.35, 0.5, 0.75, 1.0])
ap.add_argument("--keep", type=float, default=0.9)
ap.add_argument("--elig_px", type=float, nargs="*", default=[], help="★ 解析度感知：在該倍率每視角平均評估像素 < k 的不參與排名（這輪不剪）")
ap.add_argument("--skip_plain", action="store_true", help="不評原本的各倍率 V/C（只評 --elig_px）")
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.ssim import ssim as ssim_fn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import eval_official_test as eot

dev = torch.device("cuda")
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
N0 = model.get_xyz.shape[0]
bg = torch.zeros(3, device=dev)
tnames, tcams = eot.load_test_cameras(a.train_dir, 1.2)
idx = list(range(0, len(tnames), a.stride))
print(f"[模型] N={N0:,}｜訓練相機 {len(idx)} 台（每 {a.stride} 台取一台）", flush=True)


def scaled(cam, s):
    W, H = int(cam.width), int(cam.height)
    w, h = max(16, int(round(W * s))), max(16, int(round(H * s)))
    sx, sy = w / W, h / H
    return dataclasses.replace(cam, width=torch.tensor(w, dtype=cam.width.dtype, device=cam.width.device),
                               height=torch.tensor(h, dtype=cam.height.dtype, device=cam.height.device),
                               fx=cam.fx * sx, fy=cam.fy * sy, cx=cam.cx * sx, cy=cam.cy * sy)


VC = {}
for s in a.scales:
    V = torch.zeros(N0, device=dev, dtype=torch.float64); C = torch.zeros_like(V)
    t0 = time.time()
    with torch.no_grad():
        for i in idx:
            cam = scaled(tcams[i].to_device(dev), s)
            tm, cn = renderer(cam, model, bg_color=bg, record_transmittance=True, record_coverage=True)
            cn = cn.double()
            V += tm.double() * cn; C += cn
    VC[s] = (V, C)
    print(f"[累加] x{s:g}：{time.time() - t0:.0f} s｜被看到 {int((C > 0).sum()):,}", flush=True)

V1, C1 = VC[1.0] if 1.0 in VC else VC[max(VC)]
k = int((1 - a.keep) * N0)


def score(s):
    V, C = VC[s]
    sc = V / C.clamp_min(1.0)
    sc[C <= 0] = -1.0
    return sc


bot1 = torch.zeros(N0, dtype=torch.bool, device=dev); bot1[torch.argsort(score(1.0))[:k]] = True
pix1 = (C1 / len(idx)).float()                          # 全解析度每個視角平均評估像素（≈ 螢幕大小）
print(f"\n=== (1) 各倍率最低 {100 * (1 - a.keep):.0f}% 與全解析度最低 {100 * (1 - a.keep):.0f}% ===", flush=True)
for s in a.scales:
    b = torch.zeros(N0, dtype=torch.bool, device=dev); b[torch.argsort(score(s))[:k]] = True
    only = b & ~bot1
    qa = torch.quantile(pix1[b & bot1][:1_000_000], torch.tensor([0.5], device=dev)).item() if bool((b & bot1).any()) else float("nan")
    qo = torch.quantile(pix1[only][:1_000_000], torch.tensor([0.5], device=dev)).item() if bool(only.any()) else float("nan")
    v_only = float((V1[only] / C1[only].clamp_min(1)).median()) if bool(only.any()) else float("nan")
    print(f"  x{s:<5g} 重疊 {100 * float((b & bot1).sum()) / k:5.1f}%｜只在這個倍率被剪的 {int(only.sum()):,} 顆：全解析度每視角像素中位 {qo:.1f}"
          f"（兩邊都剪的 {qa:.1f}）、全解析度 V/C 中位 {v_only:.3g}（全部中位 {float((V1 / C1.clamp_min(1))[C1 > 0].median()):.3g}）", flush=True)

names, cams = eot.load_test_cameras(a.test_dir, 1.2)
lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
gts = {}
orig = {kk: v for kk, v in model.properties.items()}


def gt_of(i, like):
    if i not in gts:
        pil = Image.open(os.path.join(a.test_dir, "images_1.2", names[i])).convert("RGB")
        if pil.size != (like.shape[2], like.shape[1]):
            pil = pil.resize((like.shape[2], like.shape[1]), Image.LANCZOS)
        gts[i] = torch.from_numpy(np.array(pil, np.uint8)).permute(2, 0, 1).contiguous()
    return gts[i].to(dev).float() / 255.


def evaluate(label, mask):
    model.properties = orig if mask is None else {kk: v[mask] for kk, v in orig.items()}
    ps, ss, ls = [], [], []
    with torch.no_grad():
        for i in range(len(names)):
            out = renderer(cams[i].to_device(dev), model, bg_color=bg)["render"].clamp(0, 1)
            gt = gt_of(i, out)
            ps.append(float(-10 * torch.log10(((out - gt) ** 2).mean().clamp_min(1e-12))))
            ss.append(float(ssim_fn(out, gt))); ls.append(float(lpips_fn(out[None], gt[None])))
    print(f"  {label:<26} PSNR {np.mean(ps):.3f}  SSIM {np.mean(ss):.4f}  LPIPS {np.mean(ls):.4f}", flush=True)


print(f"\n=== (2) 依各倍率的 V/C 剪最低 {100 * (1 - a.keep):.0f}%，MatrixCity test {len(names)} 幀（全解析度）===", flush=True)
evaluate("不剪", None)
for s in a.scales:
    if not a.skip_plain or s == 1.0:
        m = torch.ones(N0, dtype=torch.bool, device=dev); m[torch.argsort(score(s))[:k]] = False
        evaluate(f"依 x{s:g} 的 V/C", m)
    if s >= 1.0:
        continue
    V, C = VC[s]
    pxv = C / len(idx)                                   # 這個倍率下每視角平均評估像素
    for kp in a.elig_px:
        sc = score(s).clone()
        el = pxv >= kp
        sc[~el] = float("inf")                            # 解析不出來的這輪不剪
        cut = torch.argsort(sc)[:min(k, int(el.sum()))]
        m = torch.ones(N0, dtype=torch.bool, device=dev); m[cut] = False
        ov = float(bot1[cut].sum()) / max(len(cut), 1)
        print(f"  [x{s:g} 解析度感知 >= {kp:g} px] 可排名 {100 * float(el.float().mean()):.1f}%｜剪 {len(cut):,}｜與全解析度最低 10% 重疊 {100 * ov:.1f}%", flush=True)
        evaluate(f"依 x{s:g} V/C、>= {kp:g} px 才剪", m)
print("DONE", flush=True)
