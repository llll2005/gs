"""11-29 第二輪自主研究 方向 1：V/C 的「價值」換成「拿掉它畫面會變多少」（不訓練；lab GPU）。

理論：alpha 合成下，像素顏色對每顆的 alpha 是仿射的：C_p = A + alpha_i·T_i·(c_i − c_back,i)，
  => 拿掉第 i 顆（alpha_i -> 0）畫面的改變恰好是 delta_p = −alpha_i·dC_p/dalpha_i（不是近似）。
  移除對 L2 的影響 = sum_p [2 r_p·delta_p + |delta_p|^2]；收斂後殘差小 => 主要是 R_i = sum_p |delta_p|^2。
  現行 V_i = sum_p T_i·alpha_i 看不到「後面的顏色是不是一樣」（重複的前層 V 很大、拿掉卻幾乎不變）。
估 R_i：Hutchinson——每個視角取 z_p ∈ {±1}（逐像素逐色版），L_z = sum_p z_p·C_p，
  o_i·dL_z/do_i = −sum_p z_p·delta_p（光柵器的 dL/do 不管 0.99 上限＝用未截斷的 alpha，差 ≤ 1%）=> E[(o_i·g_i)^2] = R_i（無偏）。
做法：最終版合併模型；用全部訓練相機累加 V、C（record pass）與 R（每視角一次 Hutchinson）；
  依各判準剪掉最低的 10%／20%（只用訓練視角排序，不偷看 test），評 MatrixCity test 741 幀 PSNR／SSIM／LPIPS、渲染時間。
用法（lab，cwd＝gs）：python tools/probe/removal_value_1129.py --ckpt outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt [--stride 1]
"""
import argparse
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
ap.add_argument("--stride", type=int, default=1, help="訓練相機每幾台取一台")
ap.add_argument("--keeps", type=float, nargs="+", default=[0.9, 0.8])
ap.add_argument("--crit", nargs="+", default=["V/C", "R/C", "R", "V"])
ap.add_argument("--test_stride", type=int, default=1)
ap.add_argument("--save", default="", help="把 V、C、R 存成 .pt（之後只評分可用 --load）")
ap.add_argument("--load", default="")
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
print(f"[模型] {a.ckpt} N={N0:,}", flush=True)

if a.load:
    d = torch.load(a.load)
    V, C, R = d["V"].to(dev), d["C"].to(dev), d["R"].to(dev)
    print(f"[載入] {a.load}", flush=True)
else:
    tnames, tcams = eot.load_test_cameras(a.train_dir, 1.2)
    idx = list(range(0, len(tnames), a.stride))
    V = torch.zeros(N0, device=dev, dtype=torch.float64); C = torch.zeros_like(V); R = torch.zeros_like(V)
    props = model.properties
    op = props["opacities"].detach().clone()
    others = {k: v.detach() for k, v in props.items() if k != "opacities"}
    model.properties = dict(others, opacities=torch.nn.Parameter(op.clone(), requires_grad=True))
    op_leaf = model.gaussians["opacities"]          # setter 可能包成新的 Parameter => 取模型裡實際那一個
    op_leaf.requires_grad_(True)
    t0 = time.time()
    g = torch.Generator(device=dev).manual_seed(0)
    for k, i in enumerate(idx):
        cam = tcams[i].to_device(dev)
        with torch.no_grad():
            tm, cn = renderer(cam, model, bg_color=bg, record_transmittance=True, record_coverage=True)
        cn = cn.double()
        V += tm.double() * cn; C += cn
        img = renderer(cam, model, bg_color=bg)["render"]
        z = (torch.randint(0, 2, img.shape, device=dev, generator=g) * 2 - 1).to(img.dtype)
        op_leaf.grad = None
        (img * z).sum().backward()
        gi = (op_leaf.detach() * op_leaf.grad).reshape(-1).double()
        R += gi * gi
        if (k + 1) % 500 == 0:
            print(f"  訓練相機 {k + 1}/{len(idx)}  {time.time() - t0:.0f} s", flush=True)
    model.properties = dict(others, opacities=op)
    print(f"[累加] {len(idx)} 台訓練相機 {time.time() - t0:.0f} s；被看到 {int((C > 0).sum()):,}／{N0:,}", flush=True)
    if a.save:
        torch.save({"V": V.cpu(), "C": C.cpu(), "R": R.cpu()}, a.save)
        print(f"[存] {a.save}", flush=True)

seen = C > 0
Cc = C.clamp_min(1.0)
# 診斷：V 與 R 的關係、R/V（＝每單位貢獻的「拿掉後的改變量」）分布
rv = (R / V.clamp_min(1e-12))[seen]
q = torch.quantile(rv.float()[torch.randperm(rv.numel(), device=dev)[:2_000_000]], torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
print(f"[診斷] R/V（拿掉後每單位貢獻的畫面改變）p10/中位/p90 = {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g}", flush=True)
scores = {"V/C": V / Cc, "R/C": R / Cc, "R": R, "V": V, "R/sqrtC": R / Cc.sqrt(), "sqrtRV_C": (R * V).clamp_min(0).sqrt() / Cc}
# 名次平均：V/C 與 R 各自的名次（0～1）取平均（兩種失敗模式互補：V/C 不看重複、R 看不到成對重複）
def _rank(x):
    r = torch.empty_like(x); r[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype) / max(x.numel() - 1, 1); return r
scores["rankVC_R"] = 0.5 * (_rank(V / Cc) + _rank(R))
scores["rankV_R"] = 0.5 * (_rank(V) + _rank(R))
# ★ 12-01（Gemini 提問包 Q1 的兩個離線變體）：R 是像素總和 => 偏袒巨大面元（訓練版 rkvr 單塊巨大覆蓋 x1.5～2）
#   rankVC_RC：R 也除以 C（每單位覆蓋的移除影響）再取名次平均
#   rankVC_R_cq<q>：覆蓋 C 在前 (100−q)% 的顆粒不給 R 保護（R 名次換成它自己的 V/C 名次）
scores["rankVC_RC"] = 0.5 * (_rank(V / Cc) + _rank(R / Cc))
for _q in (85, 95):
    _cth = torch.quantile(C[seen].float()[torch.randperm(int(seen.sum()), device=dev)[:2_000_000]], _q / 100.0).to(C.dtype)
    _rvc = _rank(V / Cc)
    scores[f"rankVC_R_cq{_q}"] = torch.where(C >= _cth, _rvc, 0.5 * (_rvc + _rank(R)))
for c in a.crit:
    s = scores[c].clone(); s[~seen] = -1.0
    scores[c] = s
# 各判準最低 10% 的重疊
lo = {c: set() for c in a.crit}
k10 = int(0.1 * N0)
bot = {c: torch.argsort(scores[c])[:k10] for c in a.crit}
base = torch.zeros(N0, dtype=torch.bool, device=dev); base[bot["V/C"]] = True
for c in a.crit:
    m = torch.zeros(N0, dtype=torch.bool, device=dev); m[bot[c]] = True
    print(f"[重疊] 最低 10%：{c} 與 V/C 重疊 {100 * float((m & base).sum()) / k10:.1f}%｜這批的 V 佔總 V {100 * float(V[m].sum() / V.sum()):.2f}%、"
          f"R 佔總 R {100 * float(R[m].sum() / R.sum()):.2f}%、C 佔總 C {100 * float(C[m].sum() / C.sum()):.2f}%", flush=True)

names, cams = eot.load_test_cameras(a.test_dir, 1.2)
sel = list(range(0, len(names), a.test_stride))
lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
gts = {}


def gt_of(i, like):
    if i not in gts:
        pil = Image.open(os.path.join(a.test_dir, "images_1.2", names[i])).convert("RGB")
        if pil.size != (like.shape[2], like.shape[1]):
            pil = pil.resize((like.shape[2], like.shape[1]), Image.LANCZOS)
        gts[i] = torch.from_numpy(np.array(pil, np.uint8)).permute(2, 0, 1).contiguous()
    return gts[i].to(dev).float() / 255.


orig = {k: v for k, v in model.properties.items()}


def evaluate(label, mask):
    model.properties = orig if mask is None else {k: v[mask] for k, v in orig.items()}
    ps, ss, ls, ms = [], [], [], []
    with torch.no_grad():
        for i in sel:
            cam = cams[i].to_device(dev)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = renderer(cam, model, bg_color=bg)["render"].clamp(0, 1)
            torch.cuda.synchronize(); ms.append((time.perf_counter() - t0) * 1e3)
            gt = gt_of(i, out)
            ps.append(float(-10 * torch.log10(((out - gt) ** 2).mean().clamp_min(1e-12))))
            ss.append(float(ssim_fn(out, gt))); ls.append(float(lpips_fn(out[None], gt[None])))
    n = N0 if mask is None else int(mask.sum())
    print(f"  {label:<22} N {n:>11,}  PSNR {np.mean(ps):.3f}  SSIM {np.mean(ss):.4f}  LPIPS {np.mean(ls):.4f}  渲染中位 {np.median(ms[5:]):.2f} ms", flush=True)
    return np.mean(ps)


print(f"\n=== MatrixCity test {len(sel)} 幀 ===", flush=True)
p0 = evaluate("不剪", None)
for keep in a.keeps:
    nk = int(round(N0 * keep))
    for c in a.crit:
        order = torch.argsort(scores[c], descending=True, stable=True)
        m = torch.zeros(N0, dtype=torch.bool, device=dev); m[order[:nk]] = True
        evaluate(f"留 {100 * keep:.0f}% 依 {c}", m)
print("DONE", flush=True)
