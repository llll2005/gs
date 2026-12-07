"""12-07 PPT「有無深度上限的地下層剖面圖」：從同一塊的兩個模型（拿掉深度上限整組 st1204_nocap vs 同底的完整方法 fs1130_nol2，
12-04 消融；其他設定都一樣）切同一條垂直剖面（世界 y = y0 附近 ±--half），存每顆盒內高斯在 x–z 平面上的位置、不透明度、
側看的面元方向（2D 面元兩條切向軸 x 尺度投影到 x–z，取較長那條），以及 MatrixCity 真實點雲在同一條剖面裡的點（只用來畫表面）。
只用 CPU。輸出 npz，畫圖在本機（tools/ppt_section_fig.py）。
用法（lab）：python tools/probe/section_1207.py --block 4 --ckpt nocap=outputs/lab/st1204_nocap/blocks/block_4/checkpoints/*.ckpt \
  --ckpt full=outputs/lab/fs1130_nol2/blocks/block_4/checkpoints/*.ckpt --out logs/section1207_b4.npz"""
import argparse, glob, sys
import numpy as np, torch
sys.path.insert(0, ".")
from internal.utils.citygs_partitioning_utils import PartitionCoordinates, CityGSPartitioning
from internal.density_controllers.merge_ops import _qmat

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, required=True); ap.add_argument("--ckpt", action="append", required=True)
ap.add_argument("--gt", default="data/geometry_gt/MC_Aerial/Block_all_ds.ply"); ap.add_argument("--out", required=True)
ap.add_argument("--half", type=float, default=0.004, help="剖面半寬（場景單位；0.004＝0.4 m）")
ap.add_argument("--k", type=float, default=2.0, help="面元半徑＝k 倍 σ（2σ 處不透明度剩 exp(-2)≈14%）")
ap.add_argument("--q", type=float, nargs="+", default=[0.15, 0.3, 0.45, 0.6, 0.75, 0.9], help="剖面位置＝盒內高斯 y 的分位數")
a = ap.parse_args()
D = "data/matrix_city/aerial/train/block_all"; B = a.block
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
pc = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
bb = pc.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
Rt = p["extra_data"]["rotation_transform"][:3, :3].double()
inbox = lambda m: CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=bb, coordinates=(torch.as_tensor(m).double() @ Rt.T)[:, :2])[B].numpy()

out = {}; ys = None
for c in a.ckpt:
    lab, pat = c.split("=", 1); ck = sorted(glob.glob(pat))[-1]; print(lab, ck, flush=True)
    sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    g = lambda k: sd[f"gaussian_model.gaussians.{k}"].float()
    m = g("means"); keep = inbox(m.numpy())
    m = m[keep].numpy(); o = torch.sigmoid(g("opacities")).reshape(-1)[keep].numpy(); s = torch.exp(g("scales"))[keep].numpy()
    R = _qmat(g("rotations")[keep]).numpy(); del sd
    if ys is None: ys = np.quantile(m[:, 1], a.q); out["y0"] = ys
    for k, y0 in enumerate(ys):
        # ★ 真正的剖面（12-07 第二版）：2D 面元（圓盤，半徑 --kσ）與平面 y = y0 的交線。中心落在 ±half 的抽法會漏掉大面元
        #   （被切到的機率 ∝ 面元長度），跟「地下覆蓋」的量法不一致。盤上的點 p = μ + a·s_u·t_u + b·s_v·t_v，a²+b² ≤ k²；
        #   交線：a·n_a + b·n_b = c，n = (s_u·t_u.y, s_v·t_v.y)、c = y0 − μ_y；有交線 <=> |c| ≤ k·|n|。
        nv = np.stack([s[:, 0] * R[:, 1, 0], s[:, 1] * R[:, 1, 1]], 1); nn = np.linalg.norm(nv, axis=1); c = y0 - m[:, 1]
        hit = (nn > 1e-9) & (np.abs(c) <= a.k * nn)
        nh = nv[hit] / nn[hit, None]; dd = c[hit] / nn[hit]; hh = np.sqrt(np.clip(a.k ** 2 - dd ** 2, 0, None))
        perp = np.stack([-nh[:, 1], nh[:, 0]], 1); ends = []
        for sg in (-1, 1):
            ab = nh * dd[:, None] + sg * hh[:, None] * perp
            P3 = m[hit] + ab[:, :1] * s[hit][:, :1] * R[hit][:, :, 0] + ab[:, 1:2] * s[hit][:, 1:2] * R[hit][:, :, 1]
            ends.append(P3[:, [0, 2]])
        out[f"c{k}_{lab}"] = np.concatenate([ends[0], ends[1], o[hit][:, None]], 1).astype(np.float32)   # x1, z1, x2, z2, o
        print(f"  剖面 {k}（y0 {y0:.3f}）：交線 {hit.sum():,} 條", flush=True)
        sel = np.abs(m[:, 1] - y0) < a.half
        tu = R[sel][:, :, 0] * s[sel][:, :1]; tv = R[sel][:, :, 1] * s[sel][:, 1:2]       # 兩條切向軸 x 1σ 尺度
        pu, pv = tu[:, [0, 2]], tv[:, [0, 2]]
        seg = np.where((np.linalg.norm(pu, axis=1) >= np.linalg.norm(pv, axis=1))[:, None], pu, pv)
        out[f"s{k}_{lab}"] = np.concatenate([m[sel][:, [0, 2]], o[sel][:, None], seg], 1).astype(np.float32)   # x, z, o, dx, dz
        print(f"  剖面 {k}（y0 {y0:.3f}）：{sel.sum():,} 顆", flush=True)
from plyfile import PlyData          # lab 的 open3d 缺 libX11（12-07）=> 用 plyfile 讀
v = PlyData.read(a.gt)["vertex"]; P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64); print("GT", P.shape, flush=True)
lo, hi = ys.min() - a.half, ys.max() + a.half; P = P[(P[:, 1] > lo) & (P[:, 1] < hi)]; P = P[inbox(P)]
for k, y0 in enumerate(ys):
    out[f"s{k}_gt"] = P[np.abs(P[:, 1] - y0) < a.half][:, [0, 2]].astype(np.float32); print(f"  GT 剖面 {k}：{len(out[f's{k}_gt']):,} 點")
np.savez_compressed(a.out, **out); print("ALL DONE ->", a.out)
