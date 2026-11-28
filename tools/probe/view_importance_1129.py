"""11-29 第二輪自主研究 方向 2 前提：訓練視角的重要性抽樣（不訓練；lab GPU）。

理論（SGD 變異數－成本）：每步抽一個視角 v（機率 p_v），梯度用 g_v/(N p_v) 加權 => 不偏（目標函數不變，不像視角加權 vwa 改了目標、餓死接縫）。
  固定步數的變異數 ∝ E_p[|g/(Np)|^2] = (1/N^2) Σ |g_v|^2/p_v；每步成本 c_v（渲染＋反傳的配對數）。
  單位時間的變異數 ∝ (Σ p_v c_v)(Σ |g_v|^2/p_v) ≥ (Σ |g_v| sqrt(c_v))^2，等號在 p_v ∝ |g_v|/sqrt(c_v)。
  均勻抽樣：(1/N)Σc · Σ|g|^2/N... => 效率比 rho = (mean |g| sqrt(c))^2 / (mean c · mean |g|^2)（≤ 1，越小越值得）。
  不看成本、p ∝ |g|：固定步數的變異數比 rho_g = (mean |g|)^2 / mean |g|^2，時間比 = E_p[c]/mean c。
做法：最終版合併模型（其他塊補畫面＝近似塊外遮罩的效果），對第 b 塊的訓練視角逐張 forward＋backward，
  梯度只取第 b 塊盒內的顆粒（位置、尺度、旋轉、不透明度、DC 分開算範數），成本＝該視角的配對數（record pass 覆蓋數總和）。
  loss＝0.8·L1＋1.6·L2＋0.2·(1−SSIM)（同訓練的光度項；沒有遮罩）。
⚠ 量的是訓練結束時的梯度；訓練中途的異質性可能不同（中途通常更不均勻）。Adam 逐參數正規化，SGD 的推導只是方向參考。
用法（lab，cwd＝gs）：python tools/probe/view_importance_1129.py --block 1 [--block 4]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="outputs/lab/fs1122_base10_f32")
ap.add_argument("--blocks", type=int, nargs="+", default=[1, 4])
ap.add_argument("--max_views", type=int, default=0)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.citygs_partitioning_utils import PartitionCoordinates, CityGSPartitioning
from internal.utils.ssim import ssim as ssim_fn

dev = torch.device("cuda")
D = "data/matrix_city/aerial/train/block_all"
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
pcd = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
bb0 = pcd.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
Rt = p["extra_data"]["rotation_transform"][:3, :3].float()
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(os.path.join(a.run, "checkpoints", "merged.ckpt"), device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
props = {k: v.detach() for k, v in model.properties.items()}
KEYS = [k for k in ("means", "scales", "rotations", "opacities", "shs") if k in props]
leaf = {k: torch.nn.Parameter(v.clone(), requires_grad=True) for k, v in props.items()}
model.properties = leaf
leaf = {k: model.gaussians[k] for k in props}
for k in props:
    leaf[k].requires_grad_(k in KEYS)
X = props["means"]
inboxes = CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=bb0, coordinates=(X.cpu() @ Rt.T)[:, :2])
bg = torch.zeros(3, device=dev)


def rho_report(name, g, c):
    g = np.asarray(g, dtype=np.float64); c = np.asarray(c, dtype=np.float64)
    r_cost = np.mean(g * np.sqrt(c)) ** 2 / (np.mean(c) * np.mean(g ** 2))
    r_g = np.mean(g) ** 2 / np.mean(g ** 2)
    pg = g / g.sum(); t_g = (pg * c).sum() / c.mean()
    pc = g / np.sqrt(c); pc = pc / pc.sum(); t_c = (pc * c).sum() / c.mean()
    v_c = ((g ** 2) / pc).sum() / ((g ** 2) * len(g)).sum()       # 固定步數變異數比（p∝|g|/sqrt c 對均勻）
    q = np.percentile(g / g.mean(), [10, 50, 90, 99])
    print(f"  {name:<10} |g|/平均 p10/中位/p90/p99 = {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}/{q[3]:.2f}｜"
          f"p∝|g|：同步數變異數 x{r_g:.3f}、每步成本 x{t_g:.3f}｜p∝|g|/sqrt(c)：單位時間變異數 x{r_cost:.3f}（同步數 x{v_c:.3f}、每步成本 x{t_c:.3f}）", flush=True)


for B in a.blocks:
    inb = inboxes[B].to(dev)
    bck = sorted(glob.glob(os.path.join(a.run, "blocks", f"block_{B}", "checkpoints", "*.ckpt")))[-1]
    ck = torch.load(bck, map_location="cpu", weights_only=False); dmh = ck["datamodule_hyper_parameters"]; del ck
    if getattr(dmh["parser"], "points_from", None) == "ply":
        dmh["parser"].points_from = "random"
    ts = dmh["parser"].instantiate(path=dmh["path"], output_path="/tmp", global_rank=0).get_outputs().train_set
    nv = len(ts.image_names) if a.max_views <= 0 else min(a.max_views, len(ts.image_names))
    G = {k: [] for k in KEYS}; Gall, Cs, Ls = [], [], []
    for i in range(nv):
        cam = ts.cameras[i].to_device(dev)
        with torch.no_grad():
            _, cn = renderer(cam, model, bg_color=bg, record_transmittance=True, record_coverage=True)
        Cs.append(float(cn.double().sum()))
        out = renderer(cam, model, bg_color=bg)["render"]
        H, W = out.shape[1:]
        gt = torch.from_numpy(np.asarray(Image.open(ts.image_paths[i]).convert("RGB").resize((W, H), Image.LANCZOS))).float().permute(2, 0, 1).to(dev) / 255.
        d = out - gt
        L = 0.8 * d.abs().mean() + 1.6 * (d * d).mean() + 0.2 * (1 - ssim_fn(out, gt))
        for k in KEYS:
            leaf[k].grad = None
        L.backward()
        tot = 0.0
        for k in KEYS:
            gk = leaf[k].grad[inb]
            s = float((gk.double() ** 2).sum())
            G[k].append(np.sqrt(s)); tot += s
        Gall.append(np.sqrt(tot)); Ls.append(float(L))
    print(f"\n=== 第 {B} 塊：{nv} 張訓練視角（盒內 {int(inb.sum()):,} 顆）｜成本（配對數）/平均 p10/中位/p90 = "
          + "/".join(f"{x:.2f}" for x in np.percentile(np.array(Cs) / np.mean(Cs), [10, 50, 90])) + " ===", flush=True)
    rho_report("全部參數", Gall, Cs)
    for k in KEYS:
        rho_report(k, G[k], Cs)
    rho_report("loss 當代理", Ls, Cs)
    print(f"  |g| 與成本的相關 {np.corrcoef(Gall, Cs)[0, 1]:+.2f}｜|g| 與 loss 的相關 {np.corrcoef(Gall, Ls)[0, 1]:+.2f}", flush=True)
print("DONE")
