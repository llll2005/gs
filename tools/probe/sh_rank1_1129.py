"""11-29 使用者「把共通影響的參數合併、只記一個式子」的前提量測（不訓練；lab GPU）。

最終版每顆的視角項＝7 個基底係數 x 3 色版（矩陣 M_i [7 x 3]，基底 U [15 x 7] 正交）。
若三個色版的視角變化是同一個形狀（只差倍數）=> M_i 秩 1 => M_i = a_i t_i^T（a＝7 個共用係數、t＝3 色的色調）=> 21 個 float 變 7+2。
  (1) 每顆 M_i 的奇異值：秩 1 能量比例 s1^2/Σs^2 的分布（用 V＝Σ T·α 加權的版本另列）；色調 t 與白色、與 DC 顏色的夾角。
  (2) 不重訓、直接把每顆換成：秩 1（自由色調）／秩 1、色調＝白（無彩）／秩 1、色調＝DC 顏色方向／只留 DC，評 MatrixCity test 741 幀
      （是損失的上限：重訓時其他參數會補）。
用法（lab，cwd＝gs）：python tools/probe/sh_rank1_1129.py [--ckpt outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt]
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt")
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--only", nargs="*", default=[], help="只跑這幾個替換（標籤開頭字）；空＝全部")
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.utils.ssim import ssim as ssim_fn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import eval_official_test as eot

dev = torch.device("cuda")
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
sb = ck.get("sh_basis")
assert sb is not None, "這個 ckpt 沒有低維 SH（sh_basis）"
U = sb["U"].float()                                            # [15, K]
M = ck["state_dict"]["gaussian_model.gaussians.shs_rest"].float()   # [N, K, 3]
DC = ck["state_dict"]["gaussian_model.gaussians.shs_dc"].float()    # [N, 1, 3]
del ck
N, K, _ = M.shape
print(f"[模型] N={N:,}、視角項 {K} 維 x 3 色版；基底 U {tuple(U.shape)}", flush=True)

# (1) 秩 1 能量
Md = M.to(dev)
G = Md.transpose(1, 2) @ Md                                    # [N, 3, 3]：奇異值² ＝ G 的特徵值（比對 1600 萬個小矩陣做 SVD 輕）
_ev, _evec = [], []
for _s in range(0, N, 1_000_000):                              # cusolver 的批次大小有上限 => 分段
    _a, _b = torch.linalg.eigh(G[_s:_s + 1_000_000])
    _ev.append(_a); _evec.append(_b)
ev, evec = torch.cat(_ev), torch.cat(_evec); del _ev, _evec
e = ev.flip(-1).clamp_min(0)
frac = (e[:, 0] / e.sum(-1).clamp_min(1e-20)).cpu()
tot = e.sum(-1).cpu()
q = torch.quantile(frac[torch.randperm(N)[:2_000_000]], torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])).tolist()
print(f"\n=== (1) 每顆視角項矩陣的秩 1 能量比例 s1²/Σs² ===\n  分位 p10/p25/中位/p75/p90 = " + " / ".join(f"{x:.3f}" for x in q), flush=True)
print(f"  能量加權（大視角項的顆粒權重大）：{float((frac * tot).sum() / tot.sum()):.3f}｜>0.9 的顆粒 {100 * float((frac > 0.9).float().mean()):.1f}%", flush=True)
t = evec[:, :, 2]                                              # 最大特徵值的特徵向量＝色調（3 維）
del G, evec
w = torch.ones(3, device=dev) / 3 ** 0.5
cw = (t @ w).abs()
c0 = DC.to(dev)[:, 0, :] * 0.28209479177387814 + 0.5
cd = (t * (c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-6))).sum(-1).abs()
for lab, x in (("色調與白色", cw), ("色調與 DC 顏色方向", cd)):
    qq = torch.quantile(x[torch.randperm(N, device=dev)[:2_000_000]], torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
    print(f"  {lab}的 |cos| p10/中位/p90 = {qq[0]:.3f} / {qq[1]:.3f} / {qq[2]:.3f}", flush=True)

# (2) 不重訓的替換
def proj_tint(T):                                              # 秩 1、色調固定為 T（[N,3] 單位向量）：a = M T
    T = T / T.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (Md @ T[:, :, None]) @ T[:, None, :]
# ★ 用到才算（16M 顆一次全部算好會爆顯存）
variants = [("原樣（8 維）", lambda: Md), ("秩 1、自由色調（7+2 個）", lambda: proj_tint(t)),
            ("秩 1、色調＝白（7 個）", lambda: proj_tint(w.expand(N, 3))), ("秩 1、色調＝DC 顏色（7 個）", lambda: proj_tint(c0)),
            ("只留 DC", lambda: torch.zeros_like(Md))]
if a.only:
    variants = [v for v in variants if any(v[0].startswith(o) for o in a.only)]
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
props = {k: v for k, v in model.properties.items()}
assert "shs" in props and props["shs"].shape[1] == 16, f"預期展開後的 shs [N,16,3]，拿到 {props.get('shs', torch.zeros(0)).shape}"
names, cams = eot.load_test_cameras(a.test_dir, 1.2)
sel = list(range(0, len(names), a.stride))
lp = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
bg = torch.zeros(3, device=dev)
gts = {}
Ud = U.to(dev)
print(f"\n=== (2) 不重訓直接替換，MatrixCity test {len(sel)} 幀 ===", flush=True)
for lab, mk in variants:
    Mv = mk()
    rest = torch.einsum("lk,nkc->nlc", Ud, Mv); del Mv
    torch.cuda.empty_cache()
    shs = torch.cat([props["shs"][:, :1, :], rest.to(props["shs"].dtype)], 1)
    model.properties = dict(props, shs=shs)
    ps, ss, ls = [], [], []
    with torch.no_grad():
        for i in sel:
            out = renderer(cams[i].to_device(dev), model, bg_color=bg)["render"].clamp(0, 1)
            if i not in gts:
                pil = Image.open(os.path.join(a.test_dir, "images_1.2", names[i])).convert("RGB")
                if pil.size != (out.shape[2], out.shape[1]):
                    pil = pil.resize((out.shape[2], out.shape[1]), Image.LANCZOS)
                gts[i] = torch.from_numpy(np.array(pil, np.uint8)).permute(2, 0, 1).contiguous()
            gt = gts[i].to(dev).float() / 255.
            ps.append(float(-10 * torch.log10(((out - gt) ** 2).mean().clamp_min(1e-12))))
            ss.append(float(ssim_fn(out, gt))); ls.append(float(lp(out[None], gt[None])))
    print(f"  {lab:<24} PSNR {np.mean(ps):.3f}  SSIM {np.mean(ss):.4f}  LPIPS {np.mean(ls):.4f}", flush=True)
    model.properties = props; del rest, shs; torch.cuda.empty_cache()
print("DONE", flush=True)
