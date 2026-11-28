"""11-29 幾何約束重設計（Gemini 回覆後）的前提量測（不訓練；lab GPU）。

問的是：最上層有多漏？畫面有多依賴「先驗表面後面」的顆粒？Gemini 的「不看遮擋的 3D 單側投影」（中位數判在先驗後面）會不會誤判立面？
做法（最終版合併模型、第 b 塊訓練視角每 --stride 張取一張）：
  - 每個視角：顆粒中心投到影像，取該像素的校正深度（可靠＋躺平遮罩才算）；中心深度 > (1+margin)·先驗深度 => 這個視角判「在後面」。
  - 「只留前面」渲染：把這個視角判在後面的顆粒拿掉再渲染 => alpha_front；在可靠躺平先驗像素上 1 − alpha_front > 0.15 的比例＝漏光率。
  - 完整 vs 只留前面：對 GT 的 PSNR（畫面依賴後面顆粒的程度）。
  - 逐顆累計「判在後面」的票（有效視角 >= 3 且過半＝Gemini 的 r_i 中位數 > margin）：被判的顆數、其中立面（|n_z| < 0.3）佔比＝舊問題（立面被判地下）的代理。
用法（lab，cwd＝gs）：python tools/probe/geo_leak_1129.py --blocks 1 4 [--stride 20]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="outputs/lab/fs1122_base10_f32")
ap.add_argument("--blocks", type=int, nargs="+", default=[1, 4])
ap.add_argument("--stride", type=int, default=20)
ap.add_argument("--margin", type=float, default=0.01)
ap.add_argument("--leak", type=float, default=0.15)
ap.add_argument("--o1", action="store_true", help="★ 使用者 11-29：另外把全部顆粒 opacity 設 1、alpha 上限 0.999（若光柵器支援）再量一次 => 殘留透明是 opacity < 1 還是面元之間的高斯衰減縫")
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.citygs_partitioning_utils import PartitionCoordinates, CityGSPartitioning

dev = torch.device("cuda")
D = "data/matrix_city/aerial/train/block_all"
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(os.path.join(a.run, "checkpoints", "merged.ckpt"), device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
props = {k: v for k, v in model.properties.items()}
X = props["means"]
N = X.shape[0]
q = model.get_rotation.detach(); q = q / q.norm(dim=-1, keepdim=True)
w_, x_, y_, z_ = q.unbind(-1)
nz = (1 - 2 * (x_ * x_ + y_ * y_)).abs()
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
pcd = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
bb0 = pcd.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
Rt = p["extra_data"]["rotation_transform"][:3, :3].float()
inboxes = CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=bb0, coordinates=(X.cpu() @ Rt.T)[:, :2])
bg = torch.zeros(3, device=dev)


def psnr(a_, b_):
    return float(-10 * torch.log10(((a_ - b_) ** 2).mean().clamp_min(1e-12)))


for B in a.blocks:
    inb = inboxes[B].to(dev)
    bck = sorted(glob.glob(os.path.join(a.run, "blocks", f"block_{B}", "checkpoints", "*.ckpt")))[-1]
    ck = torch.load(bck, map_location="cpu", weights_only=False); dmh = ck["datamodule_hyper_parameters"]; del ck
    if getattr(dmh["parser"], "points_from", None) == "ply":
        dmh["parser"].points_from = "random"
    ts = dmh["parser"].instantiate(path=dmh["path"], output_path="/tmp", global_rank=0).get_outputs().train_set
    votes = torch.zeros(N, device=dev); valid = torch.zeros(N, device=dev)
    leak_px = tot_px = 0
    ps_full, ps_front, alpha_full_leak = [], [], []
    res_T = {"原樣": [], "opacity=1": []}; dps_o1 = []
    for i in range(0, len(ts.image_names), a.stride):
        nm = ts.image_names[i]
        ft = os.path.join(D, "estimated_depths_tri", nm + ".npy"); fr = os.path.join(D, "estimated_depths_tri_rel", nm + ".npy"); fm = os.path.join(D, "cap_masks_flat", nm)
        if not (os.path.exists(ft) and os.path.exists(fr) and os.path.exists(fm)):
            continue
        inv = torch.from_numpy(np.load(ft).squeeze()).float().to(dev)
        rl = torch.from_numpy(np.load(fr)).to(dev)
        fl = torch.from_numpy(cv2.imread(fm, cv2.IMREAD_UNCHANGED)).to(dev) > 0
        ok = ((rl & 7) <= 1) & ((rl >> 3) <= 3) & (inv > 1e-6) & fl          # 可靠＋躺平（同深度上限用的像素）
        H0, W0 = inv.shape
        cam = ts.cameras[i].to_device(dev)
        W, H = int(cam.width), int(cam.height)
        Rm = cam.R.float(); Tm = cam.T.float()
        pc = X @ Rm.T + Tm
        zc = pc[:, 2]
        u = (pc[:, 0] / zc.clamp_min(1e-6) * cam.fx + cam.cx) * (W0 / W); v = (pc[:, 1] / zc.clamp_min(1e-6) * cam.fy + cam.cy) * (H0 / H)
        ui, vi = u.long(), v.long()
        ins = (zc > 0) & (ui >= 0) & (ui < W0) & (vi >= 0) & (vi < H0)
        okc = torch.zeros(N, dtype=torch.bool, device=dev)
        okc[ins] = ok[vi[ins], ui[ins]]
        zp = torch.zeros(N, device=dev); zp[okc] = 1.0 / inv[vi[okc], ui[okc]]
        behind = okc & (zc > (1 + a.margin) * zp)
        votes += behind.float(); valid += okc.float()
        with torch.no_grad():
            o_full = renderer(cam, model, bg_color=bg)
            model.properties = {k: t[~behind] for k, t in props.items()}
            o_front = renderer(cam, model, bg_color=bg)
            model.properties = props
        img = o_full["render"].clamp(0, 1)
        gt = torch.from_numpy(np.asarray(Image.open(ts.image_paths[i]).convert("RGB").resize((W, H), Image.LANCZOS))).float().permute(2, 0, 1).to(dev) / 255.
        ps_full.append(psnr(img, gt)); ps_front.append(psnr(o_front["render"].clamp(0, 1), gt))
        af = torch.nn.functional.interpolate(o_front["rend_alpha"][None], size=(H0, W0), mode="area")[0, 0]
        aa = torch.nn.functional.interpolate(o_full["rend_alpha"][None], size=(H0, W0), mode="area")[0, 0]
        res_T["原樣"].append((1 - af)[ok].reshape(-1)[::7].float().cpu())
        if a.o1:
            p1 = dict(props, opacities=torch.ones_like(props["opacities"]))
            _am = getattr(renderer, "alpha_max_999", False)
            if hasattr(renderer, "alpha_max_999"):
                renderer.alpha_max_999 = True
            with torch.no_grad():
                model.properties = p1; o1f = renderer(cam, model, bg_color=bg)
                model.properties = {k: t[~behind] for k, t in p1.items()}; o1b = renderer(cam, model, bg_color=bg)
                model.properties = props
            if hasattr(renderer, "alpha_max_999"):
                renderer.alpha_max_999 = _am
            af1 = torch.nn.functional.interpolate(o1b["rend_alpha"][None], size=(H0, W0), mode="area")[0, 0]
            res_T["opacity=1"].append((1 - af1)[ok].reshape(-1)[::7].float().cpu())
            dps_o1.append(psnr(o1b["render"].clamp(0, 1), gt) - psnr(o1f["render"].clamp(0, 1), gt))
        lk = ok & ((1 - af) > a.leak)
        leak_px += int(lk.sum()); tot_px += int(ok.sum())
        if bool(lk.any()):
            alpha_full_leak.append(float(aa[lk].mean()))
    for lab_, xs in res_T.items():
        if xs:
            xx = torch.cat(xs)
            qq = torch.quantile(xx[torch.randperm(xx.numel())[:2_000_000]], torch.tensor([0.5, 0.9, 0.99])).tolist()
            print(f"  [{lab_}] 只留先驗前面時，躺平先驗像素的殘留透明 1−α：中位 {qq[0]:.4f}、p90 {qq[1]:.4f}、p99 {qq[2]:.4f}", flush=True)
    if dps_o1:
        print(f"  [opacity=1、alpha 上限 0.999] 拿掉後面顆粒的 PSNR 差 {np.mean(dps_o1):+.3f}（原樣 {np.mean(ps_front) - np.mean(ps_full):+.3f}）", flush=True)
    fl_ = inb & (valid >= 3) & (votes > 0.5 * valid)
    nin = int(inb.sum())
    print(f"\n=== 第 {B} 塊（訓練視角每 {a.stride} 張取一張，{len(ps_full)} 張；margin {a.margin:g}）===", flush=True)
    print(f"  可靠躺平先驗像素上，「只留先驗前面的顆粒」漏光（1−alpha > {a.leak:g}）的比例：{100 * leak_px / max(tot_px, 1):.2f}%"
          f"｜這些像素在完整模型的 alpha 平均 {np.mean(alpha_full_leak) if alpha_full_leak else float('nan'):.3f}（＝靠後面的顆粒補上）", flush=True)
    print(f"  對 GT 的 PSNR：完整 {np.mean(ps_full):.3f}｜拿掉這個視角判在後面的顆粒 {np.mean(ps_front):.3f}（差 {np.mean(ps_front) - np.mean(ps_full):+.3f}）", flush=True)
    print(f"  Gemini 式「中位數在先驗後面」（有效視角 >= 3 且過半）：盒內 {int(fl_.sum()):,}／{nin:,} 顆（{100 * float(fl_.sum()) / max(nin, 1):.1f}%）"
          f"｜其中立面（|n_z| < 0.3）{100 * float((fl_ & (nz < 0.3)).sum()) / max(int(fl_.sum()), 1):.1f}%、躺平（|n_z| > 0.8）{100 * float((fl_ & (nz > 0.8)).sum()) / max(int(fl_.sum()), 1):.1f}%"
          f"｜盒內全部顆粒的立面佔比 {100 * float((inb & (nz < 0.3)).sum()) / max(nin, 1):.1f}%", flush=True)
print("DONE", flush=True)
