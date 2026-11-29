"""11-29 alpha 上限 1（alpha_max_one）的正確性檢查（本機 GPU、不訓練）。
  (A) 兩顆平行面元（前面 opacity＝1、後面另一個顏色）：中心像素的顏色與 alpha，上限 0.99／0.999／1 三種。
      上限 1 時前面那顆必須畫得出來（原本「飽和那一顆不混合就停」會把它整顆丟掉），後面那顆只剩 1e-6 級。
  (A2) 同一場景，上限 1：有限差分 vs autograd（前面那顆的位置／log 尺度／旋轉、後面那顆的 DC 顏色＝走 T/(1−α) 反推的路徑）；lean 與完整路徑。
  (A3) 前面那顆中心剛好落在像素中心（alpha 真的頂到上限）：梯度全部有限、後面那顆的顏色梯度 ≈ 1e-6 級。
  (B) 真模型、全部 opacity 設 1：上限 1 的 lean／完整 forward＋backward，梯度有沒有 NaN／inf；和上限 0.999 的影像差多少。
用法：python tools/probe/check_alpha_one_1129.py [--ckpt ...] [--keep 0.3]
"""
import argparse
import math
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/view_block_1_texref1129/checkpoints/view_block_1_texref1129.ckpt")
ap.add_argument("--keep", type=float, default=0.3)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
import eval_official_test as eot
import diff_trim_surfel_rasterization as _R

assert getattr(_R, "ALPHA_ONE_SUPPORTED", False), "光柵器沒有 ALPHA_ONE_SUPPORTED —— 沒重編"
dev = torch.device("cuda")
torch.manual_seed(0)
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=False, pre_activate=False)
for f in ("absgrad_gate", "record_reduce", "tile_cull", "trim_running_vc", "trim_running_warp"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
for f in ("lean_train", "bwd_sat_skip", "bwd_reduce", "bwd_pair_bit", "bwd_pair_bit_warp", "skip_box", "inv_homog", "exact_strip_cull"):
    if hasattr(renderer, f):
        setattr(renderer, f, True)
bg = torch.zeros(3, device=dev)
names_t, cams = eot.load_test_cameras("data/matrix_city/aerial/test/block_all_test_official2", 1.2)
cam = cams[0].to_device(dev)
keep_props = {k: v.data.clone() for k, v in model.gaussians.items()}


def set_mode(m):
    renderer.alpha_max_999 = (m == "0.999")
    renderer.alpha_max_one = (m == "1")


def quat_from_R(m):
    w = math.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])


Rc = cam.R.double().cpu().numpy(); Tc = cam.T.double().cpu().numpy()
C = -Rc.T @ Tc; fwd = Rc[2]
W, H = int(cam.width), int(cam.height)
fx, fy, cx, cy = float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy)


def two_surfels(snap_center):
    """前面一顆（opacity logit 20 => sigmoid 在 float32＝1）、後面一顆（opacity logit 2）；法向朝相機。"""
    Rm = np.stack([Rc[0], Rc[1], -fwd], 1)                     # 面元 u、v 軸＝相機的 x、y，法向朝相機
    q = quat_from_R(Rm)
    mu_f = C + fwd * 0.8
    if snap_center:                                            # 把前面那顆的中心投影對到像素中心 => 中心像素 G＝1
        pc = Rc @ mu_f + Tc
        px, py = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
        tx, ty = math.floor(px) + 0.5, math.floor(py) + 0.5
        dcam = np.array([(tx - cx) / fx * pc[2], (ty - cy) / fy * pc[2], pc[2]])
        mu_f = Rc.T @ (dcam - Tc)
    mu_b = mu_f + fwd * 0.05
    with torch.no_grad():
        for k, v in keep_props.items():
            model.gaussians[k] = nn.Parameter(v[:2].clone(), requires_grad=True)
        g = model.gaussians
        g["means"].data[0] = torch.tensor(mu_f, dtype=torch.float32, device=dev)
        g["means"].data[1] = torch.tensor(mu_b, dtype=torch.float32, device=dev)
        g["rotations"].data[:] = torch.tensor(q, dtype=torch.float32, device=dev)
        sc = g["scales"].data
        sc[0] = torch.log(torch.tensor([0.01, 0.007] + [0.01] * (sc.shape[1] - 2), dtype=torch.float32, device=dev))
        sc[1] = torch.log(torch.tensor([0.02, 0.02] + [0.02] * (sc.shape[1] - 2), dtype=torch.float32, device=dev))
        g["opacities"].data[0] = 20.0
        g["opacities"].data[1] = 2.0
        for k in g:
            if k.startswith("shs"):
                g[k].data.zero_()
        dc = g["shs_dc"] if "shs_dc" in g else g["shs"]
        dc.data[0, 0] = torch.tensor([1.5, -1.5, -1.5], device=dev)   # 前面紅
        dc.data[1, 0] = torch.tensor([-1.5, -1.5, 1.5], device=dev)   # 後面藍
    pc = Rc @ mu_f + Tc
    return int(fx * pc[0] / pc[2] + cx), int(fy * pc[1] / pc[2] + cy)


print("===== (A) 兩顆平行面元：中心像素 =====", flush=True)
for snap in (False, True):
    px, py = two_surfels(snap)
    for m in ("0.99", "0.999", "1"):
        set_mode(m)
        with torch.no_grad():
            o = renderer(cam, model, bg_color=bg)
        c = o["render"][:, py, px].tolist(); al = float(o["rend_alpha"][0, py, px])
        print(f"  {'中心對齊像素' if snap else '一般位置'} 上限 {m:<5}：中心像素 RGB ({c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f})｜alpha {al:.7f}"
              f"｜1−alpha {1 - al:.2e}", flush=True)

print("===== (A2) 有限差分 vs autograd（一般位置；loss 只放在 0.05 < alpha < 0.995 的像素＝不碰「飽和就停」會跳的地方）=====", flush=True)
dkey = "shs_dc" if "shs_dc" in model.gaussians else "shs"
for mode, flogit in (("1", 20.0), ("0.99", 20.0), ("1", 3.0)):
 two_surfels(False)
 with torch.no_grad():
    model.gaussians["opacities"].data[0] = flogit
 set_mode(mode)
 with torch.no_grad():
    o0 = renderer(cam, model, bg_color=bg)
    Wa = torch.randn_like(o0["render"]) * ((o0["rend_alpha"] > 0.05) & (o0["rend_alpha"] < 0.995)).float()
 for lean in (True, False):
     kw = {"_lean": True} if lean else {}
     for p_ in model.gaussians.values():
         p_.grad = None
     ((renderer(cam, model, bg_color=bg, **kw)["render"] * Wa).sum()).backward()
     out = []
     for key, idx, eps in (("means", 0, 1e-4), ("scales", 0, 1e-3), ("rotations", 0, 1e-3), (dkey, 0, 1e-3), (dkey, 1, 1e-3), ("means", 1, 1e-4)):
         g = model.gaussians[key].grad[idx].detach().clone().reshape(-1)
         rel = []
         for _ in range(4):
             v = torch.randn(g.shape[0], device=dev); v /= v.norm()
             p0 = model.gaussians[key].data[idx].clone()
             vals = []
             for sg in (1, -1):
                 model.gaussians[key].data[idx] = p0 + sg * eps * v.reshape(p0.shape)
                 with torch.no_grad():
                     vals.append(float((renderer(cam, model, bg_color=bg, **kw)["render"] * Wa).double().sum()))
             model.gaussians[key].data[idx] = p0
             num = (vals[0] - vals[1]) / (2 * eps); an = float((g * v).sum())
             rel.append(abs(num - an) / max(abs(an), abs(num), 1e-12))
         out.append(f"{key}[{'前' if idx == 0 else '後'}] {np.median(rel):.1e}")
     print(f"  上限 {mode} 前面 logit {flogit:g} {'lean' if lean else '完整'}：相對差中位 " + "｜".join(out), flush=True)

print("===== (A3) 上限 1、中心對齊像素（alpha 頂到上限）：梯度有限？ =====", flush=True)
px, py = two_surfels(True)
for lean in (True, False):
    kw = {"_lean": True} if lean else {}
    for p_ in model.gaussians.values():
        p_.grad = None
    o = renderer(cam, model, bg_color=bg, **kw)
    Wc = torch.zeros_like(o["render"]); Wc[:, py, px] = 1.0
    (o["render"] * Wc).sum().backward()
    fin = all(bool(torch.isfinite(p_.grad).all()) for p_ in model.gaussians.values() if p_.grad is not None)
    gb = model.gaussians[dkey].grad[1].abs().max().item(); gf = model.gaussians[dkey].grad[0].abs().max().item()
    print(f"  {'lean' if lean else '完整'}：梯度全部有限 {'✅' if fin else '⛔'}｜中心像素對前面 DC 的梯度 {gf:.3e}、對後面 DC {gb:.3e}（後面被擋住，應該 ≈ 1e-6 x 前面）", flush=True)

print("===== (A4) 面元核心飽和（opacity_gain 2、上限 1）：有限差分 vs autograd（loss 放在前面那顆的飽和核心＝截斷區）=====", flush=True)
two_surfels(False)
set_mode("1")
for gain in (2.0,):
    renderer.opacity_gain = gain
    with torch.no_grad():
        o0 = renderer(cam, model, bg_color=bg)
        Wa = torch.randn_like(o0["render"]) * (o0["rend_alpha"] > 0.9999).float()
    for lean in (True, False):
        kw = {"_lean": True} if lean else {}
        for p_ in model.gaussians.values():
            p_.grad = None
        ((renderer(cam, model, bg_color=bg, **kw)["render"] * Wa).sum()).backward()
        out = []
        for key, idx, eps in (("means", 0, 1e-4), ("scales", 0, 1e-3), ("rotations", 0, 1e-3), (dkey, 0, 1e-3)):
            g = model.gaussians[key].grad[idx].detach().clone().reshape(-1)
            num_l, an_l = [], []
            for _ in range(4):
                v = torch.randn(g.shape[0], device=dev); v /= v.norm()
                p0 = model.gaussians[key].data[idx].clone(); vals = []
                for sg in (1, -1):
                    model.gaussians[key].data[idx] = p0 + sg * eps * v.reshape(p0.shape)
                    with torch.no_grad():
                        vals.append(float((renderer(cam, model, bg_color=bg, **kw)["render"] * Wa).double().sum()))
                model.gaussians[key].data[idx] = p0
                num_l.append((vals[0] - vals[1]) / (2 * eps)); an_l.append(float((g * v).sum()))
            out.append(f"{key} 數值 {np.median(np.abs(num_l)):.2e}／autograd {np.median(np.abs(an_l)):.2e}")
        print(f"  倍數 {gain:g} {'lean' if lean else '完整'}（截斷區像素 {int((o0['rend_alpha'] > 0.9999).sum())}）：" + "｜".join(out), flush=True)
renderer.opacity_gain = 1.0

print("===== (B) 真模型、opacity 全設 1 =====", flush=True)
with torch.no_grad():
    km = torch.rand(keep_props["means"].shape[0], device=dev) < a.keep
    for k, v in keep_props.items():
        model.gaussians[k] = nn.Parameter(v[km].clone(), requires_grad=True)
    model.gaussians["opacities"].data[:] = 20.0
best, ci = -1, 0
with torch.no_grad():
    for i in range(0, len(names_t), 5):
        nv = int((renderer(cams[i].to_device(dev), model, bg_color=bg)["radii"] > 0).sum())
        if nv > best:
            best, ci = nv, i
cam = cams[ci].to_device(dev)
print(f"  test 幀 {names_t[ci]}：畫面內 {best:,} 顆", flush=True)
imgs = {}
for m in ("0.999", "1"):
    set_mode(m)
    for lean in (True, False):
        kw = {"_lean": True} if lean else {}
        for p_ in model.gaussians.values():
            p_.grad = None
        o = renderer(cam, model, bg_color=bg, **kw)
        loss = (o["render"] * torch.randn_like(o["render"])).sum()
        loss.backward()
        bad = sum(int((~torch.isfinite(p_.grad)).sum()) for p_ in model.gaussians.values() if p_.grad is not None)
        nimg = int((~torch.isfinite(o["render"])).sum())
        imgs[(m, lean)] = o["render"].detach()
        print(f"  上限 {m:<5} {'lean' if lean else '完整'}：影像非有限值 {nimg}｜梯度非有限值 {bad} {'✅' if bad == 0 and nimg == 0 else '⛔'}"
              f"｜alpha 平均 {float(o['rend_alpha'].mean()):.4f}", flush=True)
for lean in (True, False):
    d = (imgs[("1", lean)] - imgs[("0.999", lean)]).abs()
    print(f"  {'lean' if lean else '完整'}：上限 1 vs 0.999 影像差 平均 {float(d.mean()):.2e}、最大 {float(d.max()):.3f}"
          f"｜差 > 1/255 的像素 {100 * float((d.max(0).values > 1 / 255).float().mean()):.2f}%", flush=True)
print("DONE", flush=True)
