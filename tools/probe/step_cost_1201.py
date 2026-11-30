"""12-01 離線「每步成本」量測（不訓練；Gemini 提問包 Q1／Q5，紀錄/給Gemini_現行算法優化_1130.md §6）。

拿一個合併 ckpt，裁成某個區域（4x4 的一塊／2x2 的一塊／全場景），用該區域的訓練相機跑「訓練步的形狀」：
  lean forward -> L1 -> backward -> FusedAdam（同訓練用的光柵器 extension kernel），逐段同步計時，記峰值顯存。
用途：
  Q1  rkvr 全場景純訓練 +4.3% 從哪來：同光柵器換模型（模型效應）／同模型換光柵器（編譯差）／同模型同光柵器開關 R 累加（kernel 成本）
      => --modes none vc rkvr（none＝70% 之後沒有 trim 累加；vc＝現行 trim 期；rkvr＝trim 期多累加 R）
  Q5  4x4 一塊 vs 2x2 一塊 vs 全場景：每步時間、峰值顯存、每台相機看到的顆數（= 2x2 能不能放進 6 GB、每步貴幾倍）
另附 fused-SSIM forward＋backward 在各解析度的時間（Q3「SSIM 隔步算」最多能省多少的上限）。
⚠ 近似：合併模型裁到盒內＝訓練結束時盒內的顆粒；實際訓練每塊還有盒外的 B／C 區顆粒、遮罩、海面物件 => 只看相對比較。
⚠ 計時逐段同步（沒有 CPU／GPU 重疊）；只比同一支工具、同一台卡的數字。
用法（lab，cwd＝gs，[solo]）：
  python tools/probe/step_cost_1201.py --ckpt outputs/lab/fs1130_shw/checkpoints/merged.ckpt --blocks 4 --label b4
  python tools/probe/step_cost_1201.py --ckpt ... --partition <2x2 partitions.pt> --blocks 0 --label 2x2b0
  python tools/probe/step_cost_1201.py --ckpt ... --blocks all --label 全場景
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--train_dir", default="data/matrix_city/aerial/train/block_all")
ap.add_argument("--partition", default="data/matrix_city/aerial/train/block_all/partition/partitions-dim_4_4_visibility_0.08/partitions.pt")
ap.add_argument("--blocks", nargs="+", default=["all"], help="分區檔裡的塊號（可多個＝聯集）；all＝不裁、全部相機")
ap.add_argument("--no_crop", action="store_true", help="不裁模型（單塊 ckpt 用）；相機仍照 --blocks")
ap.add_argument("--views", type=int, default=60, help="從區域的訓練相機均勻取幾台")
ap.add_argument("--warm", type=int, default=5)
ap.add_argument("--modes", nargs="+", default=["none"], choices=["none", "vc", "rkvr"])
ap.add_argument("--scales", type=float, nargs="+", default=[1.0], help="訓練解析度倍率（1.0＝全解析度＝原圖 /1.2；低解析度階段 0.35／0.5／0.75）")
ap.add_argument("--no_adam", action="store_true")
ap.add_argument("--ssim_bench", action="store_true")
ap.add_argument("--label", default="")
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.citygs_partitioning_utils import CityGSPartitioning, PartitionCoordinates
import eval_official_test as eot

dev = torch.device("cuda")
torch.manual_seed(0)
import diff_trim_surfel_rasterization as _R
print(f"[光柵器] {os.path.dirname(_R.__file__)}｜removal_acc {'有' if getattr(_R, 'REMOVAL_ACC_SUPPORTED', False) else '沒有'}"
      f"｜SH 白色 {'有' if getattr(_R, 'SH_WHITE_SUPPORTED', False) else '沒有'}", flush=True)

model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=False, pre_activate=False)
N_all = model.n_gaussians

# ── 區域：盒子與相機 ──
P = torch.load(a.partition, map_location="cpu")
assert not P["scene_config"]["contract"], "收縮空間的分區未實作"
ids = P["partition_coordinates"]["id"]
pdir = os.path.dirname(a.partition)
all_blocks = a.blocks == ["all"]
if all_blocks:
    cam_names = None
else:
    blks = [int(b) for b in a.blocks]
    cam_names = set()
    for b in blks:
        x, y = int(ids[b][0]), int(ids[b][1])
        with open(os.path.join(pdir, f"{x:03d}_{y:03d}.txt")) as f:
            cam_names |= {ln.strip() for ln in f if ln.strip()}
    if not a.no_crop:
        coords = PartitionCoordinates(id=P["partition_coordinates"]["id"], xy=P["partition_coordinates"]["xy"])
        boxes = coords.get_bounding_boxes(P["scene_config"]["partition_size"], enlarge=0.)
        Rp = P["extra_data"]["rotation_transform"][:3, :3].float()
        with torch.no_grad():
            xy = (model.gaussians["means"].data.float().cpu() @ Rp.T)[:, :2]
            inb = CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=boxes, coordinates=xy)   # [NB, N]
            km = inb[blks].any(0).to(dev)
            for k in list(model.gaussians.keys()):
                model.gaussians[k] = nn.Parameter(model.gaussians[k].data[km].clone())
N = model.n_gaussians
for f in ("absgrad_gate", "tile_cull", "record_reduce"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
print(f"[模型] {a.ckpt}｜全部 {N_all:,} 顆 -> 區域 {N:,} 顆｜塊 {a.blocks}（{os.path.basename(pdir)}）", flush=True)

# ── 相機（每個解析度各載一次；down_sample = 1.2 / scale，同 dataparser 的 round 規則）──
names0, _c0 = eot.load_test_cameras(a.train_dir, 1.2)
sel_all = [i for i, n in enumerate(names0) if cam_names is None or n in cam_names]
if cam_names is not None:
    assert len(sel_all) == len(cam_names), f"分區檔的相機名有 {len(cam_names) - len(sel_all)} 個在 sparse 裡找不到"
sel = [sel_all[int(round(j))] for j in np.linspace(0, len(sel_all) - 1, min(a.views, len(sel_all)))]
print(f"[相機] 區域 {len(sel_all):,} 台（全部 {len(names0):,}）=> 均勻取 {len(sel)} 台", flush=True)

params = [p for p in model.gaussians.values() if isinstance(p, nn.Parameter)]
opt = None
if not a.no_adam:
    from internal.optimizers import _FusedAdam
    opt = _FusedAdam([{"params": [p], "name": k} for k, p in model.gaussians.items()], lr=1e-6)
static_mib = sum(p.numel() * p.element_size() for p in params) / 2 ** 20
bg = torch.zeros(3, device=dev)
sync = torch.cuda.synchronize


def set_mode(m):
    if m == "none":
        renderer.trim_running_vc = False
    else:
        renderer.trim_running_vc = True
        renderer.trim_running_score = "vc" if m == "vc" else "rkvr"
        renderer._acc_stop = False
        model._trim_state = None          # 累加器掛在模型上（renderer._trim_state）；每個模式從 0 開始


rows = []
for sc in a.scales:
    _, cams = eot.load_test_cameras(a.train_dir, 1.2 / sc)
    for m in a.modes:
        set_mode(m)
        tf, tb, ta, vis, pk = [], [], [], [], []
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for k, i in enumerate([sel[j % len(sel)] for j in range(a.warm)] + sel):
            cam = cams[i].to_device(dev)
            sync(); t0 = time.perf_counter()
            out = renderer(cam, model, bg_color=bg, _lean=True)
            img = out["render"]
            loss = (img - 0.5).abs().mean()
            sync(); t1 = time.perf_counter()
            loss.backward()
            sync(); t2 = time.perf_counter()
            if opt is not None:
                opt.step(); opt.zero_grad(set_to_none=True)
            else:
                for p in params:
                    p.grad = None
            sync(); t3 = time.perf_counter()
            if k >= a.warm:
                tf.append((t1 - t0) * 1e3); tb.append((t2 - t1) * 1e3); ta.append((t3 - t2) * 1e3)
                vis.append(int((out["radii"] > 0).sum()))
            del out, img, loss
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        resv = torch.cuda.max_memory_reserved() / 2 ** 30
        tot = np.array(tf) + np.array(tb) + np.array(ta)
        W, H = int(cams[sel[0]].width), int(cams[sel[0]].height)
        r = dict(label=a.label, mode=m, scale=sc, N=N, n_cam=len(sel_all), step=float(np.median(tot)), mean=float(np.mean(tot)),
                 fwd=float(np.median(tf)), bwd=float(np.median(tb)), adam=float(np.median(ta)), vis=float(np.median(vis)), peak=peak, resv=resv)
        rows.append(r)
        print(f"[步成本] {a.label}｜{m:<4}｜解析度 x{sc:g}（{W}x{H}）｜N {N:,}｜區域相機 {len(sel_all):,}｜"
              f"每步 中位 {r['step']:.2f} ms（平均 {r['mean']:.2f}）＝ forward {r['fwd']:.2f} ＋ backward {r['bwd']:.2f} ＋ Adam {r['adam']:.2f}｜"
              f"每台相機畫面內顆數中位 {r['vis']:,.0f}｜峰值配置 {peak:.2f} GiB、保留 {resv:.2f} GiB（參數本身 {static_mib / 1024:.2f} GiB）", flush=True)

if len(a.modes) > 1:
    for sc in a.scales:
        base = next(r for r in rows if r["scale"] == sc and r["mode"] == a.modes[0])
        for r in rows:
            if r["scale"] == sc and r is not base:
                print(f"[差] {a.label} x{sc:g}：{r['mode']} 對 {base['mode']} 每步 {100 * (r['step'] / base['step'] - 1):+.1f}%"
                      f"（backward {100 * (r['bwd'] / base['bwd'] - 1):+.1f}%）", flush=True)

if a.ssim_bench:
    from fused_ssim import fused_ssim
    for sc in (0.35, 0.5, 0.75, 1.0):
        _, cams = eot.load_test_cameras(a.train_dir, 1.2 / sc)
        W, H = int(cams[0].width), int(cams[0].height)
        x = torch.rand(1, 3, H, W, device=dev, requires_grad=True); y = torch.rand(1, 3, H, W, device=dev)
        ts = []
        for k in range(30):
            sync(); t0 = time.perf_counter()
            s = fused_ssim(x, y); (1 - s).backward()
            sync(); ts.append((time.perf_counter() - t0) * 1e3)
            x.grad = None
        tl = []
        for k in range(30):
            sync(); t0 = time.perf_counter()
            l1 = (x - y).abs().mean(); l1.backward()
            sync(); tl.append((time.perf_counter() - t0) * 1e3)
            x.grad = None
        print(f"[SSIM] 解析度 x{sc:g}（{W}x{H}）：fused-SSIM forward＋backward 中位 {np.median(ts[5:]):.3f} ms｜L1 forward＋backward {np.median(tl[5:]):.3f} ms", flush=True)
print("DONE", flush=True)
