"""11-29 白色秩 1 SH（shs_rest [N,K,1]）的光柵器正確性檢查（本機 GPU、不訓練）。
  (1) forward：白色 [N,K,1] vs 三個色版數值相同的 [N,K,3]（舊基底模式）=> 影像逐位元相同？
  (2) backward（lean／完整）：白色的梯度＝三色版梯度相加？其他參數的梯度逐位元相同？
  (3) backward 內的 SH Adam（驗證模式寫出梯度）：rest 的梯度＝(2) 的白色梯度？更新後的參數＝手算 Adam（同 shAdam1 公式）？
用法：python tools/probe/check_sh_white_1129.py [--ckpt ...] [--keep 0.3]
"""
import argparse
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "."); sys.path.insert(0, "tools")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="outputs/lab/view_block_1_texref1129/checkpoints/view_block_1_texref1129.ckpt")
ap.add_argument("--keep", type=float, default=0.3)
ap.add_argument("--K", type=int, default=7)
a = ap.parse_args()

from internal.utils.gaussian_model_loader import GaussianModelLoader
import eval_official_test as eot
import diff_trim_surfel_rasterization as _R

assert getattr(_R, "SH_WHITE_SUPPORTED", False), "光柵器沒有 SH_WHITE_SUPPORTED —— 沒重編"
dev = torch.device("cuda")
torch.manual_seed(0)
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, device=dev, eval_mode=False, pre_activate=False)
for f in ("absgrad_gate", "record_reduce", "tile_cull", "trim_running_vc", "trim_running_warp"):
    if hasattr(renderer, f):
        setattr(renderer, f, False)
for f in ("lean_train", "bwd_sat_skip", "bwd_reduce", "bwd_pair_bit", "bwd_pair_bit_warp", "skip_box", "inv_homog", "exact_strip_cull"):
    if hasattr(renderer, f):
        setattr(renderer, f, True)
with torch.no_grad():
    km = torch.rand(model.n_gaussians, device=dev) < a.keep
    for k in list(model.gaussians.keys()):
        model.gaussians[k] = nn.Parameter(model.gaussians[k].data[km].clone())
N = model.n_gaussians
# 基底：全場景 M̄ 的保留 DC Schur 特徵向量（同 renderer._sh_basis_convert）
Mb = torch.from_numpy(np.load("configs/sh_basis_matrixcity_aerial.npz")["Mbar"]).double()
m00, m0r, Mrr = Mb[0, 0], Mb[0, 1:], Mb[1:, 1:]
es, Uf = torch.linalg.eigh(Mrr - torch.outer(m0r, m0r) / m00)
U = Uf.flip(1)[:, :a.K].float().contiguous().to(dev)
_R.set_sh_basis(U)
model._sh_U = U
aw = (torch.randn(N, a.K, 1, device=dev) * 0.2).contiguous()
names_t, cams = eot.load_test_cameras("data/matrix_city/aerial/test/block_all_test_official2", 1.2)
best, ci = -1, 0
with torch.no_grad():
    model.gaussians["shs_rest"] = nn.Parameter(aw.expand(-1, -1, 3).contiguous())
    for i in range(0, len(names_t), 5):
        nv = int((renderer(cams[i].to_device(dev), model, bg_color=torch.zeros(3, device=dev))["radii"] > 0).sum())
        if nv > best:
            best, ci = nv, i
cam = cams[ci].to_device(dev)
bg = torch.zeros(3, device=dev)
print(f"[模型] N={N:,}｜test 幀 {names_t[ci]} 畫面內 {best:,} 顆｜基底 K={a.K}", flush=True)


def run(rest, lean, W=None, sh_adam=None):
    model.gaussians["shs_rest"] = nn.Parameter(rest.clone())
    for p in model.gaussians.values():
        p.grad = None
    kw = {"_lean": True} if lean else {}
    if sh_adam is not None:
        kw["_sh_adam"] = sh_adam
    o = renderer(cam, model, bg_color=bg, **kw)
    img = o["render"]
    if W is None:
        return img.detach(), None
    (img * W).sum().backward()
    return img.detach(), {k: (v.grad.detach().clone() if v.grad is not None else None) for k, v in model.gaussians.items()}


r3 = aw.expand(-1, -1, 3).contiguous()
for lean in (True, False):
    i3, _ = run(r3, lean)
    i1, _ = run(aw, lean)
    W = torch.randn_like(i3)
    _, g3 = run(r3, lean, W)
    _, g1 = run(aw, lean, W)
    same_img = bool(torch.equal(i3, i1))
    gs = g3["shs_rest"].sum(-1, keepdim=True); gw = g1["shs_rest"]
    rel = float((gs - gw).abs().max() / gs.abs().max().clamp_min(1e-20))
    _, g3b = run(r3, lean, W)   # 同一個三色版輸入再跑一次：原子加的順序不固定 => 自己對自己的差＝雜訊底
    def _md(x, y):
        return max(float((x[k] - y[k]).abs().max() / x[k].abs().max().clamp_min(1e-20)) for k in x if k != "shs_rest" and x[k] is not None)
    d_self, d_wt = _md(g3, g3b), _md(g3, g1)
    others = d_wt <= 3 * max(d_self, 1e-7)
    print(f"  {'lean' if lean else '完整'}：影像逐位元相同 {'✅' if same_img else '⛔'}｜白色梯度 vs 三色版相加 最大相對差 {rel:.1e} {'✅' if rel < 1e-5 else '⛔'}"
          f"｜其他參數梯度：白色 vs 三色版相對差 {d_wt:.1e}、三色版跑兩次 {d_self:.1e} {'✅' if others else '⛔'}（shs_rest 梯度形狀 {tuple(gw.shape)}）", flush=True)

# (3) backward 內的 SH Adam（驗證模式）
dc = model.gaussians["shs_dc"].data
b1, b2, eps, lr_dc, lr_r = 0.9, 0.999, 1e-15, 0.0025, 0.000125
st = 3
bc1, bc2 = 1 - b1 ** st, 1 - b2 ** st
ssd, ssr = -lr_dc / bc1, -lr_r / bc1
bcs = bc2 ** 0.5
m_dc = torch.rand_like(dc) * 1e-3; v_dc = torch.rand_like(dc) * 1e-6
m_r = torch.rand_like(aw) * 1e-3; v_r = torch.rand_like(aw) * 1e-6
hp = torch.tensor([b1, 1 - b1, b2, 1 - b2, eps, ssd, bcs, ssr, bcs, 1.0, 1.0], dtype=torch.float32)
dbg = {}
W = torch.randn_like(run(aw, True)[0])
_, gref = run(aw, True, W)
m_r0, v_r0 = m_r.clone(), v_r.clone()
model.gaussians["shs_dc"] = nn.Parameter(dc.clone())
model.gaussians["shs_rest"] = nn.Parameter(aw.clone())
for p in model.gaussians.values():
    p.grad = None
o = renderer(cam, model, bg_color=bg, _lean=True, _sh_adam=(m_dc.clone(), v_dc.clone(), m_r, v_r, None, hp, dbg))
(o["render"] * W).sum().backward()
grest = dbg.get("g_rest")
p_new = model.gaussians["shs_rest"].data
if grest is None:
    print("  ⛔ 驗證模式沒有寫出 g_rest", flush=True)
else:
    rel = float((grest.view_as(aw) - gref["shs_rest"]).abs().max() / gref["shs_rest"].abs().max().clamp_min(1e-20))
    g = grest.view_as(aw)
    mi = m_r0 * b1 + (1 - b1) * g; vi = v_r0 * b2 + (1 - b2) * g * g
    p_exp = aw + ssr * mi / (vi.sqrt() / bcs + eps)
    rel2 = float((p_new - p_exp).abs().max() / (p_exp - aw).abs().max().clamp_min(1e-20))
    print(f"  backward 內 Adam：rest 梯度 vs 一般 backward 最大相對差 {rel:.1e} {'✅' if rel < 1e-5 else '⛔'}"
          f"｜更新後參數 vs 手算 Adam（相對更新量）{rel2:.1e} {'✅' if rel2 < 1e-3 else '⛔'}｜參數形狀 {tuple(p_new.shape)}", flush=True)
_R.set_sh_basis(torch.zeros(0))
print("DONE", flush=True)
