"""
3DGS-MCMC adapted for 2D Gaussian Surfels (2DGS).

Base: `MCMCDensityController` (internal/density_controllers/mcmc_density_controller.py),
which is written for 3DGS (3D scale). This subclass makes three minimal, code-level
adaptations so MCMC's relocation + noise work on Gaussian2D (2D surfel scale). See
`紀錄/MCMC整合分析.md` and `紀錄/主線_Gaussian效率.md` §3 for the rationale.

Why these three (verified against source, 2026-06-07):
  1. relocation scale dim — gsplat `compute_relocation` requires scales [N, 3] (CUDA loops
     i<3). But the relocation coefficient comes ONLY from opacity (CUDA `cuda_rasterizer/
     utils.cu`: opacity_new = 1-(1-o)^(1/N); coeff = o/denom(o); scale_new = coeff*scale_old),
     so it is scale-dimension-agnostic. We pad the 2D scale with a zero 3rd component, call
     gsplat, then truncate back to 2D — exact for the two real components.
  2. noise geometry — the parent shapes xyz noise by the 3D covariance. For a 2D surfel the
     normal-direction scale is implicitly 0; building a real 3D covariance would push new
     points OFF the surfel plane along the normal, destroying the geometry 2DGS fits. We pad
     the 2D scale with a zero normal component before `compute_cov_3d`, so the covariance has
     zero normal variance and the noise stays in the tangent plane.
  3. setup — the parent only registers the noise hook when `initialize_from is None`, and it
     clobbers opacities/scales (would destroy our alpha=0.99 depth-init prior). We register
     the hook unconditionally and skip the clobber whenever we initialize from a prior.
"""

from dataclasses import dataclass
import math
import time
from typing import Dict, Tuple

import torch
from lightning import LightningModule
from gsplat.relocation import compute_relocation

from internal.utils.gaussian_projection import compute_cov_3d
from .density_controller import DensityControllerImpl, Utils
from .mcmc_density_controller import MCMCDensityController, MCMCDensityControllerImpl


def hole_candidates(alpha, z, inv, A, margin: float):
    """★ 2026-11-02 MCMC 補洞放點的像素：A（第一表面在本塊）且單目有效（inv>0），
    α<0.5（洞）或 α>=0.5 但渲染深度比單目深 1+margin 倍（看穿）。全部 [H, W]；回傳 (洞, 看穿) 兩個 bool 圖。"""
    ok = A & (inv > 1e-6)
    zm = 1.0 / inv.clamp_min(1e-6)
    holes = ok & (alpha < 0.5)
    deeper = ok & (alpha >= 0.5) & (z > zm * (1.0 + margin))
    return holes, deeper


@torch.no_grad()
def sfm_vis_votes(X, R, T, fx, fy, cx, cy, W, H, dmin, dmax, cell: int, k_px: float, behind_max: float = 0.0, return_cover_all: bool = False,
                  behind_max_mask=None, return_side: bool = False):
    """★ 2026-11-05 SfM 視線一致性（使用者：取代「離 SfM 多遠」——那會把『沒有證據』當成『有證據說是空的』，誤傷少 SfM 的高樓）。
    每個 SfM 觀測代表「相機到點的連線上是空的、點的後面被它擋住」。對 K 台相機（R [K,3,3]、T [K,3]：x_cam = R x + T，COLMAP 慣例；
    fx..cy [K]；W、H 像素），dmin／dmax [K, Hc, Wc]＝該相機觀測到的可靠 SfM 點在每個 cell x cell 像素格裡的最近／最遠深度（沒有點＝nan）。
    顆粒 X [N,3] 投影到每台相機，容差 tol＝k_px x 深度 / fx（像素足跡，不用場景單位常數）：
      free  ＝ 落在有 SfM 的格、而且比該格最近的 SfM 點還近 tol 以上（在相機到觀測點的視線上 => 空區，例如海面上方的浮塊）
      behind＝ 落在有 SfM 的格、而且比該格最遠的 SfM 點還遠 tol 以上（被觀測到的表面擋住，例如路面下方）
      cover ＝ 落在有 SfM 的格（有證據的相機數）
      inview＝ 在相機視野內（不論格裡有沒有 SfM）
    回傳四個 [N] int 計數。
    ★ 2026-11-08 behind_max > 0：比該格最遠的 SfM 點還遠 behind_max x tol 以上的那台相機整台不算（既不算 behind、也不算 cover）——
      它看到的是別的表面（例如從大樓背面看到背面立面，牆在它後面一整棟樓的厚度），對這顆所在的局部表面沒有資訊。
      使用者 11-08「test 圖牆面有些地方糊」：v4（rep 0.1）把少 SfM 的牆 52.8% 判成地下（清楚的牆 19.2%）=> 增生被擋、粒子餓死；
      K=10：糊牆 5.6%、清楚牆 1.2%、真地下層（路面下 1~10 m）48.6% -> 35.5%、地面 0.1%（scratchpad behind_cap_check_1108.py）。
      return_cover_all=True 時多回傳 cover_all（不排除落後太多的相機；空區票比例與 noup 的「沒證據」照舊用它）。
    ★ 2026-11-08 behind_max_mask [N] bool（None＝全部顆粒都套 behind_max）：只有 True 的顆粒套落後上限，其餘照舊用全部相機（v4）。
      BM 臂（K 10 套全部）牆面粒子 4.7 -> 11.6、但地下覆蓋 1.24 -> 3.25：路面下 10～30 m 的顆粒 v4 判地下 91.5%、K10 只剩 1.0%
      （深的地下層本來就落後很多 => 證據整台被排除）=> 只對比局部地面高的顆粒放寬（sfm_vis_behind_max_above）。"""
    N = X.shape[0]
    free = torch.zeros(N, dtype=torch.int32, device=X.device)
    behind = torch.zeros_like(free); cover = torch.zeros_like(free); inview = torch.zeros_like(free)
    cover_all = torch.zeros_like(free) if return_cover_all else None
    sx = torch.zeros(N, dtype=torch.float32, device=X.device) if return_side else None
    sy = torch.zeros_like(sx) if return_side else None
    Hc, Wc = dmin.shape[1], dmin.shape[2]
    for k in range(R.shape[0]):
        Xc = X @ R[k].T + T[k]
        z = Xc[:, 2]
        zs = z.clamp_min(1e-6)
        u = fx[k] * Xc[:, 0] / zs + cx[k]; v = fy[k] * Xc[:, 1] / zs + cy[k]
        ok = (z > 1e-6) & (u >= 0) & (v >= 0) & (u < W[k]) & (v < H[k])
        cu = (u / cell).long().clamp(0, Wc - 1); cv = (v / cell).long().clamp(0, Hc - 1)
        dm = dmin[k][cv, cu].float(); dM = dmax[k][cv, cu].float()
        has = ok & torch.isfinite(dm)
        tol = k_px * z / fx[k]
        if behind_max > 0:
            near = z <= dM + behind_max * tol
            hv = has & (near if behind_max_mask is None else (near | ~behind_max_mask))
        else:
            hv = has
        free += (hv & (z < dm - tol)).int()
        bk = hv & (z > dM + tol)
        behind += bk.int()
        cover += hv.int(); inview += ok.int()
        if cover_all is not None:
            cover_all += has.int()
        if sx is not None:                                                    # 被擋的相機在顆粒的哪個水平方位（世界 +z 朝上）
            d = (-(R[k].T @ T[k]))[None, :2] - X[:, :2]
            d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            sx += torch.where(bk, d[:, 0], 0.0); sy += torch.where(bk, d[:, 1], 0.0)
    out = (free, behind, cover, inview, cover_all) if return_cover_all else (free, behind, cover, inview)
    if sx is not None:
        out = out + (torch.hypot(sx, sy) / behind.clamp_min(1).float(),)
    return out


def sfm_ground_grid(P, lo, shape, cell: float, win: int = 5, q: float = 0.1):
    """★ 2026-11-08 局部地面高度格（sfm_vis_behind_max_above 用）：P [M,3] 可靠 SfM 點（numpy）；lo [2]、shape (nx, ny)、cell 邊長（場景單位）。
    每格取 SfM z 的 q 分位，再取 win x win 窗內最小值（牆邊的格拿到旁邊路面的高度；整棟樓頂內部仍是樓頂）；窗內沒有 SfM＝+inf。回傳 numpy float32 [nx, ny]。"""
    import numpy as np
    from scipy.ndimage import minimum_filter
    nx, ny = int(shape[0]), int(shape[1])
    ci = np.floor((P[:, :2] - np.asarray(lo)[None]) / cell).astype(np.int64)
    ok = (ci[:, 0] >= 0) & (ci[:, 0] < nx) & (ci[:, 1] >= 0) & (ci[:, 1] < ny)
    g = np.full(nx * ny, np.inf, dtype=np.float64)
    if ok.any():
        cid = ci[ok, 0] * ny + ci[ok, 1]; z = P[ok, 2]
        o = np.lexsort((z, cid)); u, f, c = np.unique(cid[o], return_index=True, return_counts=True)
        g[u] = z[o][f + (c * q).astype(np.int64)]
    return minimum_filter(g.reshape(nx, ny), size=win, mode="constant", cval=np.inf).astype(np.float32)


def sfm_ground_lookup(X, grid, lo, cell: float):
    """X [N,3] torch => 每顆所在格的局部地面高度（格外＝+inf）。grid／lo 是 torch（同裝置）。"""
    ci = torch.floor((X[:, :2] - lo[None]) / cell).long()
    nx, ny = grid.shape
    ok = (ci[:, 0] >= 0) & (ci[:, 0] < nx) & (ci[:, 1] >= 0) & (ci[:, 1] < ny)
    out = torch.full((X.shape[0],), float("inf"), device=X.device)
    out[ok] = grid[ci[ok, 0], ci[ok, 1]]
    return out


def behind_above_params(c, P) -> Tuple[float, float, str]:
    """落後上限的高度條件：回傳（局部地面格邊長、離地門檻、說明）。P＝可靠 SfM 點 [M,3]（numpy）。
    sfm_vis_behind_max_above_nn >= 0（11-09）：兩者都是 SfM 最近鄰間距中位的倍數（不帶場景單位）；否則沿用 11-08 的場景單位寫法（2 m 格、BH 臂）。"""
    k = float(getattr(c, "sfm_vis_behind_max_above_nn", -1.0))
    if k >= 0:
        from internal.metrics.geom_gate import median_nn_distance
        nn = median_nn_distance(P)
        kc = float(getattr(c, "sfm_vis_ground_cell_nn", 6.0))
        return kc * nn, k * nn, f"門檻 {k:g} 倍、格 {kc:g} 倍 SfM 最近鄰間距中位 {nn:.4g}"
    return 0.02, float(getattr(c, "sfm_vis_behind_max_above", -1.0)), "場景單位（11-08 BH 寫法）"


def backproject(u, v, z, fx, fy, cx, cy, w2c):
    """像素中心 (u, v)（已含 +0.5）＋相機 z => 世界座標；w2c 是 gspl 的 world_to_camera（列向量版：[p,1] @ w2c）。
    與 geom_gate.DepthSupport.update 的投影 u = fx·x/z + cx 互逆。"""
    pc = torch.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, torch.ones_like(z)], -1)
    return (pc @ torch.linalg.inv(w2c))[:, :3]


def mono_normals(zm, rows, cols, fx, fy, cx, cy, w2c, cam_center):
    """單目深度圖在 (rows, cols) 的表面法向（右鄰、下鄰差分的叉積；朝向相機）。鄰居無效時退回「面向相機」。"""
    H, W = zm.shape
    r1 = (rows + 1).clamp_max(H - 1); c1 = (cols + 1).clamp_max(W - 1)
    def P(r, c):
        return backproject(c.float() + 0.5, r.float() + 0.5, zm[r, c], fx, fy, cx, cy, w2c)
    p0, px, py = P(rows, cols), P(rows, c1), P(r1, cols)
    n = torch.cross(px - p0, py - p0, dim=-1)
    view = cam_center[None] - p0
    view = view / view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    nn_ = n.norm(dim=-1, keepdim=True)
    good = (nn_[:, 0] > 1e-12) & (c1 != cols) & (r1 != rows) & torch.isfinite(nn_[:, 0])
    n = torch.where(good[:, None], n / nn_.clamp_min(1e-12), view)
    return n * torch.sign((n * view).sum(-1, keepdim=True) + 1e-12)


def frame_from_normal(n):
    """法向 => 面元旋轉矩陣（欄＝t1, t2, n）。"""
    ref = torch.where(n[:, 2:3].abs() < 0.9, torch.tensor([[0., 0., 1.]], device=n.device), torch.tensor([[1., 0., 0.]], device=n.device))
    t1 = torch.cross(n, ref, dim=-1); t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.cross(n, t1, dim=-1)
    return torch.stack([t1, t2, n], -1)


def ramp(step: int, a: int, b: int) -> float:
    """a 步之前 0、b 步之後 1、中間線性。"""
    if step <= a:
        return 0.0
    return 1.0 if step >= b else (step - a) / max(b - a, 1)


@dataclass
class MCMC2DGSDensityController(MCMCDensityController):
    """MCMC density controller for 2D Gaussian surfels. Same config as the 3DGS MCMC
    controller (cap_max, noise_lr, densify_*, min_opacity, N_max); only the impl differs."""

    screen_size_prune_px: int = -1
    """>0 enables screen-size recycling: at each densify event, Gaussians whose max screen
    radius over the last interval exceeds this many pixels are added to the dead mask and
    recycled by relocation. MCMC has no counterpart of vanilla ADC's max_screen_size prune,
    so mid-opacity near-camera monsters (radius ∝ scale/depth, single splat can cover the
    whole frame) survive both relocation (opacity > min_opacity) and contribution trimming
    (transmittance > 0) while their rasterizer buffers (∝ intersections) blow up 6GB VRAM.
    Measured on MC-aerial block_12: cameras fly z 1.5-5.0 through content airspace, nearest
    point-camera distance 0.017, 106k point-camera pairs within 1.0 → deterministic OOM at
    step ~3-4k. -1 keeps the stock MCMC behavior."""

    densify_grad_scaler: float = 0.0
    """gaussian_splatting.py:433 reads this when the metric emits an `extra_loss` (CityGSV2
    hard-depth reg) to rebalance the viewspace-grad used for *gradient-based* densification.
    MCMC densifies via relocate/add_new (not viewspace grad), so this is irrelevant here.
    0.0 makes `max(scaler * ratio, 1.0) == 1.0` → the viewspace grad is left unchanged (no-op);
    both backward passes still accumulate into the real parameter grads."""

    min_opacity_final: float = -1.
    """Zombie-recycling fix (2026-07-19): if > 0, exponentially anneal the relocation
    death line from `min_opacity` up to this value between densify_from_iter and
    min_opacity_anneal_end_iter. Root cause being fixed: the opacity-L1 equilibrium
    parks crushed points at o~0.01-0.05, ABOVE the 0.005 death line — they never die,
    never relocate, never render (sub-pixel dust), yet occupy cap and model VRAM
    (measured b12: 96.6% of points carry 0.1% of render mass). Raising the line past
    the parking band converts zombies back into relocation supply. The exponential
    curriculum (Gemini round-5 endorsed) avoids a one-shot relocation storm."""

    min_opacity_anneal_end_iter: int = 15_000
    """step at which the annealed death line reaches min_opacity_final"""

    min_opacity_anneal_start_iter: int = -1
    """step at which the death-line annealing starts; -1 = densify_from_iter.
    Gemini round-6 'condensation forcing' recipe sets this to the densify TAIL
    (e.g. 30k -> 42k): losers are pushed over the death line while relocation is
    still on, so they are recycled into probes instead of piling up as zombies
    when relocation shuts off."""

    harvest_dust_trim_interval: int = -1
    """>0 enables periodic dust trimming DURING the harvest phase (after
    densify_until_iter): every this many steps, prune points that are both
    near-transparent (opacity < harvest_dust_opacity) and sub-pixel
    (max tangent scale < harvest_dust_px). Rationale (2026-07-19 audits): dust
    forms progressively during harvest (0.3% at 42k -> 86.5% at 60k) as the
    L1s crush condensation losers, and with relocation off nothing removes the
    corpses — they render nothing (verified -0.000 dB / bit-identical on b12)
    while paying O(N) projection + optimizer + model-VRAM tax for 18k steps.
    -1 keeps stock behavior."""

    harvest_dust_opacity: float = 0.05

    harvest_dust_px: float = 0.00155
    """scene-units size of one pixel at typical view distance (b12-calibrated);
    scale this with your scene if reusing elsewhere"""

    add_ratio: float = 1.05
    """每個 densify 事件的族群成長倍率（`add_new_gs`: N -> min(cap, add_ratio*N)）。
    3dgs-mcmc 原版寫死 1.05；改成可調是為了壓縮排程（總步數砍半 => 事件數也砍半 =>
    每次變動量要提高，族群才到得了 cap）。

    ⚠ 與 `contribution_prune_interval` / `prune_ratio` 有破平衡關係：
        break-even interval = prune_interval x ln(add_ratio) / (-ln(1-prune_ratio))
      densification_interval 大於它 => 族群衰減。預設組（1.05 / 500 / 0.1）的破平衡點是 231.5。
    ⚠ 調高會讓族群更早撞 cap => 撞到之後全是 churn，而 §12.21/§12.25 證實那段是淨負的
      => 調高 add_ratio 時要同步把 `densify_until_iter` 往前拉。
    """

    # ── RTG-SLAM 式的透明修正層（§11.9）────────────────────────────────────────
    transparent_corrector: float = 0.0
    """>0 時：relocation 的目的地若其父代是「高誤差 + 高不透明」，就把新粒子的 opacity
    直接設成本值（例 0.1），而**不是**用 MCMC Eq.9 的分裂公式。0.0 = 關閉（現行行為）。

    來源（研究總覽 §11.9，已逐句核對 `參考論文/3641519.3657455.pdf` §3.1-3.2）：
    RTG-SLAM 對「已承諾的不透明高斯做錯了」的處理**不是解鎖它**（RTG 的 opacity 是二元的
    0.99/0.1 且 `lr_α = 0`，根本沒有梯度），而是
      "we add a transparent (α = 0.1) Gaussian to correct color errors together with the
       stable Gaussian"
    理由（原文）："such Gaussians with low opacity do not cause a significant attenuation of
    light energy, and the color impact to other views is little... during depth rendering,
    they are automatically filtered out by δ_α"。

    為什麼對我方有意義：§11.7 量到**好視角是靠大量半透明粒子做出來的**
    （opacity<0.1 佔 47~49%），壞視角反而高不透明多（>0.9 佔 18~23%）。
    RTG 的設計正好解釋了「半透明多」為什麼是好事：修顏色而不擋光、不干擾幾何。

    ⚠ 這**破壞 MCMC Eq.9 的 alpha 守恆**（那正是重點：RTG 不守恆，它是「加修正」不是「分裂」）。
    ⚠ 與 `err_unlock_frac` 是**互斥的兩個假說**：那個壓低已存在的粒子（我自己發明的），
      這個新增低不透明的伴隨粒子（RTG 的做法）。**不要同時開**，否則分不出是誰的功勞。
    ⚠ RTG 用 RGB-D 感測器的公制深度，我方是單目估計（8.6% 誤差）——機制可搬，精度不會跟著搬。
    """

    transparent_corrector_min_opacity: float = 0.5
    """只有父代 opacity 高於此值才觸發（低不透明的父代本來就沒擋住任何東西）。"""

    transparent_corrector_err_frac: float = 0.3
    """在符合上一條的父代裡，只取 `_err_score` 最高的這個比例。"""

    # ── 錯誤觸發的 opacity 解鎖（RTG-SLAM B4 的想法移植到 MCMC）─────────────────
    err_unlock_frac: float = 0.0
    """>0 時，每個 densify 事件把「持續高誤差 + 高不透明」的粒子 opacity 壓回
    `err_unlock_to`，讓被它們擋住的幾何重新收到梯度。0.0 = 關閉（現行行為）。

    為什麼需要（研究總覽 §11.7）：b12 最差的視角（1729/2999/3007）與最好的（2652/2643/1292）
    內容難度相同、粒子更多、沒有錯位（平移掃描峰值在 (0,0)），唯一分得開的是 **opacity 分布**：
    壞視角 opacity>0.9 的粒子佔 18~23%，好視角只有 8~9%。
    ⇒ 假說：早期把某層推到高 opacity ⇒ 後面的正確幾何永遠收不到梯度 ⇒ 自我強化的局部極小。
    這解釋了為什麼它從 step 15,000 起 45,000 步只改善 4.5%、跨六種配方 Spearman ρ=0.990。

    為什麼是這個做法而不是 vanilla 的 `opacity_reset_interval`：
      * vanilla 3DGS 每 3,000 步把**全部**opacity 壓低 —— 會連 90% 正常的區域一起打斷；
      * RTG-SLAM 的 B4（見 `rtg_stable_density_controller.py` 的 B4 段）是**錯誤觸發**的：
        只把「持續落在高誤差像素上」的粒子退回可塑狀態。本項是它在 MCMC 上的對應物。
      * 零件本來就有：`_err_score` 每一步都在累積逐顆誤差（`_accumulate_error_score`），
        目前只餵給從沒開過的 `err_guided_densify`。

    ⚠ 壓到 `err_unlock_to` 而不是壓到 0：低於 `min_opacity` 會被 MCMC 判定為 dead 並被
      relocate 搬走，那會連位置一起換掉（多一個變數）。留在原地變透明，讓最佳化自己決定。
    """

    err_unlock_to: float = 0.05
    """`err_unlock_frac` 觸發時把 opacity 壓到多少（要 > min_opacity，否則會被 relocate 搬走）。"""

    err_unlock_min_opacity: float = 0.5
    """只解鎖 opacity 高於此值的粒子 —— 低 opacity 的本來就沒擋住任何東西。"""

    err_guided_densify: float = 0.0
    """>0 steers add_new_gs toward unexplained error; 0.0 = DIAGNOSTIC ONLY (measure, change
    nothing). MCMC picks split sites with `probs = get_opacities()` -- there is no error term at
    all, so it densifies wherever mass already is, not where the render is wrong. Every other
    densifier we read uses an error-ish signal (FastGS counts high-error pixels in the footprint,
    Taming weights 8 signals, Mini-Splatting uses max-contribution area). Ours is the least
    informed of them, and the working-set audit says 89% of primitives carry 5% of render mass.

    Signal (FastGS's, approximated at tile resolution so no CUDA change is needed): per step,
    |render - gt| pooled to the 16px tile grid, gathered at each primitive's projected centre and
    accumulated until the next densify event. The buffer self-heals on any N change, which is what
    we want -- an event consumes exactly the error accumulated since the previous one.

    When >0: `probs = opacity * (1 + err_guided_densify * normalised_err)`. Multiplicative, not a
    replacement: MCMC's split formula o_new = 1-(1-o)^(1/N) divides a parent's opacity among its
    children, so sampling a low-opacity parent just makes fainter children. Keeping opacity as
    the base preserves that, and only steers where the mass goes. Taming's score is a weighted
    product for the same reason."""

    dar_lambda: float = 0.0
    """>0 enables DAR-style decoupled, COST-AWARE opacity regularization — the unified
    framework in `紀錄/現行方案與公式.md` §1. Set the metric's opacity_reg
    to 0 when using this (the point is to take the regularizer OUT of the loss).

    Derivation: the VRAM budget is a constraint, not a loss term. Relax the discrete
    "does primitive i exist" by its opacity and the Lagrangian gives

        min ℓ(θ)  s.t. Σ_i c_i·o_i ≤ B   ⇒   ∂L/∂o_i = ∂ℓ/∂o_i + λ·c_i

    so the regularization gradient IS the shadow price times the primitive's cost.
    MCMC's plain opacity L1 is the c_i ≡ 1 special case — the formal statement of this
    project's thesis that COUNT IS THE WRONG UNIT OF ACCOUNT. AdamW-GS (ICLR 2026,
    arXiv 2601.16736) fixes HOW the penalty is applied (decouple it from Adam's moments,
    precondition by 1/√v̂) but keeps c_i ≡ 1; we supply the c_i.

    Applied post-optimizer-step, so Adam's moments track only the photometric gradient:

        o_logit_i −= lr_o · min( λ · ĉ_i · u_i , dar_clip ),   u_i = √ε/√(v̂_i+ε) ∈ (0,1]
        ĉ_i = dar_cost_storage + log1p(min(r_i², H²+W²) / median(r²))

    ĉ_i is capped at the screen diagonal² (a splat cannot cost more than the frame), then
    log-compressed and median-normalised: raw radii² was measured to span 5.8e11× on b12
    because the projection Jacobian is singular as z→0. The constant term is the per-point
    model-state tax (F·4·M bytes, independent of screen footprint) — it keeps dust decaying
    slowly instead of accumulating without bound.

    Predictions (CPU-verified on b12@30k using that run's own Adam state, λ=0.05/C_t=0.25:
    dust dies in 3621 steps vs 64-106 under stock L1+Adam = 34-57x slower, fog in 1614,
    large-footprint in 519, normal geometry in 7051; cost ratio 6.98x, 0% clipped):
    sub-pixel dust gets LESS pressure than plain L1 (its c_i is tiny) so the 63% relocation
    treadmill shrinks; near-camera monsters get far MORE (their c_i explodes) so they die fast — which DAR alone cannot do, since a monster
    covers many pixels and therefore has photometric gradient that protects it.
    Also continuous (every step) rather than event-based, closing the 150-step gap in
    which monsters grow. 0.0 = off."""

    dar_cost_storage: float = 0.1
    """constant term in ĉ_i = the per-point model-state tax (人頭稅); keeps invisible dust
    under slow decay pressure so it cannot accumulate unbounded (the reg=0 failure mode)"""

    dar_eps: float = 1e-8
    """ε inside √(v̂+ε) (AdamW-GS Eq.8). Also the normaliser: u = √ε/√(v̂+ε) ∈ (0,1].
    Measured b12@30k: opacity gradients are so small (v̂ median 1.2e-17 ≪ ε) that u ≈ 1 for
    99% of points — i.e. **the DAR preconditioner is inert in this regime** and ĉ does all
    the work. Keep the term anyway: it costs nothing and engages wherever v̂ ≳ ε (early
    training, other scenes). Note (per review): v̂ is a squared-gradient EMA, so it measures
    the photometric loss's ABSOLUTE SENSITIVITY to the primitive, not a signed utility —
    "wants to be opaque" and "wants to vanish" both give large √v̂."""

    dar_clip: float = 0.25
    """C_t in AdamW-GS Eq.8. Not just numerical safety: it is a rate limit, so it sets a
    GUARANTEED MINIMUM SURVIVAL TIME for any primitive —

        t_death ≥ Δlogit / (lr_o · C_t),   Δlogit = 5.29 for o: 0.5 → 0.005 (min_opacity)

    C_t must sit ABOVE the most expensive group's stride or the clip binds and flattens ĉ's
    spread — the failure this mechanism exists to avoid. Measured b12@30k with λ=0.05:
    strides run 0.015 (normal) / 0.029 (dust) / 0.204 (large footprint), so C_t=0.25 leaves
    0% saturated and preserves the full 6.98x cost ratio, with a floor of 423 steps of life.
    C_t=0.1 clips 30% of points and collapses the ratio to 3.42x."""

    max_relocate_frac: float = 0.0
    """>0 caps how much of the population may be relocated in one densify event — a gate
    MCMC does not have (verified 2026-07-28: `relocate_gs` samples hosts by opacity with no
    volume limit and no gradient gate; Gemini's claim that MCMC-GS gates on positional
    gradient is a misattribution of vanilla ADC's split/clone criterion).

    Why it is needed (問題與應對總表 B0, the death treadmill): on b12 at 30k, 63.4% of points
    sit below the death line and ALL of them are relocated every 150 steps (616k points onto
    355k hosts). The mechanism is forced, not incidental: relocation hands a point back at
    o≈0.11 (measured), the opacity L1 walks its logit down ~lr=0.05 per step, so it crosses
    0.005 again in ~64 steps — well inside the 150-step event gap. The population never
    settles; this is why b12 is slow, why it sits near OOM, and why any mechanism that ADDS
    condemnation (condensation annealing, v/c) OOMs on top of it.

    Which dead points get the budget: the most EXPENSIVE ones first (largest screen footprint
    from the max-radii window), because recycling those is what actually reduces the binning
    load — a cost-aware relocation gate. Falls back to lowest-opacity-first when no radii
    window is available. The rest simply stay put this event (they are dust: they keep paying
    model-state VRAM but stop paying the relocation/churn cost).
    0.0 = off (stock MCMC: relocate everything)."""

    vpc_prune_frac: float = 0.0
    """>0 enables the value-per-cost recycling channel (2026-07-25). Each densify event,
    recycle the bottom `vpc_prune_frac` of Gaussians ranked by

        v_i / c_i  =  [multi-view Σ(T·α) / covered_pixels]  /  [screen tile footprint]

    i.e. render-grounded VALUE over render-grounded COST — the natural completion of the
    cost-aware thesis (we补了成本 but left value at opacity, an intrinsic property).
    Why it matters: the near-camera monster has opacity 0.028 (escapes the opacity death
    line) but a frame-filling footprint, so only a value/cost ratio catches it; the same
    criterion also kills fog (measured 82% of b12's binning intersections). Value comes
    free from the trim rasterizer's `record_transmittance` path (T·α accumulation, no CUDA
    change); cost reuses the max-radii window. 0.0 = off."""

    vpc_interval: int = 1500
    """how often (steps) to refresh the multi-view contribution estimate — it costs one
    transmittance-only render pass over the training cameras, so keep it infrequent"""

    vpc_running: bool = False
    """★ 2026-11-27（使用者「都做看看」）：`vpc_prune_frac` 改讀**最新的 V/C**＝renderer 訓練中累加的
    `V_i = Σ T·α`、`C_i = 覆蓋數`（`trim_running_vc`；與累加式剪枝同一份、同一個窗口），不再另掃相機、
    不再除第二次螢幕面積（舊式＝每像素平均貢獻 ÷ 半徑²，等於面積除兩次）。
    只在窗口裡有被看到（C > 0）的顆粒中排名；被搬走的顆粒清掉累加值（下一次剪枝不拿舊位置的 V/C 判它）。
    舊式的 −2.34 dB 是 09-13 年代分界之前量的（分數作廢）。需要 renderer.trim_running_vc。"""

    vpc_min_views: int = 100
    """`vpc_running`／`cost_add_running`／`merge_prio_vc`：V/C 窗口至少累加這麼多個訓練視角才用"""

    merge_prio_vc: bool = False
    """★ 2026-11-27（使用者「其他部分可以套成本公式嗎」→「都排」）：合併額度（每次 merge_max_frac）不夠時，優先合併 V/C 低的配對。
    配對排序鍵＝原本的配對代價 × min(prio_i, prio_j)，prio＝V/C／中位數夾到 [0.25, 4]（V/C 越低越先併）；窗口裡沒被看到的 prio＝1。
    V/C＝renderer 訓練中累加（trim_running_vc）；當前窗口不足 vpc_min_views 個視角時改用上一個窗口（renderer 在剪枝歸零前另存）。
    lab 量到額度確實會滿（互為最佳 6～8 萬對、每次只併 2.2～2.4 萬對）=> 排序會換掉被併的那一批。關＝原行為。"""

    screen_prune_emergency_px: int = -1
    """>0 enables per-STEP emergency monster recycling (decoupled from the
    densify event). After each step, if the largest screen radius seen exceeds
    this many pixels, immediately recycle the offending Gaussians instead of
    waiting up to densification_interval steps. Rationale (2026-07-20 CPU
    prediction on the b12 2M near-OOM ckpt): the binning load is SPREAD over the
    top ~5-8% largest points (not a few killable giants — top 0.1% carry only
    3.4%), which the existing screen_size_prune already targets; the failure mode
    is purely TEMPORAL — monsters grow past the OOM threshold within the 150-step
    event gap. Closing that gap to 1 step is the predicted fix, pure-Python, and
    only pays cost when a monster is actually present. Set this ABOVE the normal
    screen_size_prune_px (e.g. prune=300, emergency=600) so routine recycling
    stays on the event schedule and only true runaways trigger the per-step path.
    Requires screen_size_prune_px > 0 (shares its max-radii buffer). -1 = off."""

    vpc_report: int = 0
    """>0 時，每這麼多步量一次 v/c 並報告（**只讀，不剪枝**）。需要 `screen_size_prune_px > 0`
    （成本來自那個 max-radii 視窗）。

    要驗的是**退化定理的前提**（2026-08-25）：`archive/S11_成本模型_bug下量測_作廢.md` 自述
    「解析論證 `v_i = kappa*c_i => 選擇無自由度` 本身不依賴資料，可能仍成立，但支持它的
    **三個實測已作廢**（bug 期量的）」⇒ **前提從未在當前資料上驗證過**，
    而我一度拿這條定理擋掉整條成本感知剪枝線。

    今天的發現反而指向相反方向（§11.23）：trim 按 v 剪掉最低的 10%，卻**省不到 VRAM**
    （notrim2 多 11% 顆粒、VRAM 反而低 0.06G）⇒ 低 v 的正好是低 c 的 ⇒ 按 `v/c` 剪才會
    剪到「拿得多、給得少」的那批，而省下的 VRAM 可以換更高的 cap（顆數值 +0.541 dB/加倍）。

    報告的決定性數字是 **`bottom-k by v/c` 相對 `bottom-k by v` 多省下幾倍成本**：
      比值 ~1  => 退化成立，選子集沒有自由度 => 這條線收掉，出口只剩「改變集合」
      比值 >>1 => 有自由度 => `vpc_prune_frac` 值得跑一臂"""

    elongation_prune: float = 0.0
    """★ Elongation Filter（路徑 a：**硬剪**）。>0 時在每個 densify 事件把
    `s_max/s_min > 此值` 的粒子**直接刪除**（`_prune_points`），這是 CityGaussian V2 的做法。

    為什麼值得做（`tools/elongation_ceiling.py` + `binning_and_trim_probe.py` 實測）：
    `forward.cu:281` 的 tile 數是 `max(extent.x, extent.y)` 撐出的**正方形外接盒**
    ⇒ 長寬比 k 的粒子有 `1 - 1/k` 的 binning 是空白。speed3_b12 @60k：
    ```
    長寬比 p50=3.17  p90=13.28  p99=40.93          <- 拉長是**常態**不是罕見病理
    Σs_max² vs Σs_max·s_min => 浪費 76.5%
    剔除 >10（15.3% 顆）=> binning -31.6%，真覆蓋只 -7.3%   （4.3:1）
    剔除 >20（ 4.8% 顆）=> binning -14.0%，真覆蓋只 -1.8%   （7.9:1）
    ```
    而逐段計時量到 backward 佔 37~47%、逐顆項佔 77% ⇒ 打的是最大宗。
    ⚠ 但被剔除的那批帶著 15.8% 的不透明度質量 ⇒ 刪掉會改變畫面，不是免費的。
    ⚠ 我方是 MCMC，**沒有** CityGSV2 的 elongation filter（那在 `CityGSV2DensityController`）。
      現有的替代品是 `screen_size_prune_px`（看螢幕半徑）與 `scale_reg`（壓**平均**尺度），
      兩者都不直接看長寬比。訊號本身早就實作在
      `internal/metrics/scale_regularization_metrics.py:58`，但那個 mixin 掛在
      `VanillaMetrics` 上、我們用 `MCMCCityGSV2Metrics` ⇒ 接不到。
    """

    elongation_relocate: float = 0.0
    """★ Elongation Filter（路徑 b：**併入死亡判準、由 MCMC 搬移**）。>0 時把
    `s_max/s_min > 此值` 的粒子 OR 進 `dead_mask` ⇒ 走 relocation（搬到抽中的宿主）而非刪除。

    ⚠⚠ **這條路有一個既有的反證**：`vpc_prune_frac` 用的就是同一個機制（OR 進 dead_mask），
    實測 **-2.34 dB**（§11.34）。當時的結論是「把低 v/c 的粒子搬走會**破壞它們原本在做的事**；
    『改變集合』有效、『破壞集合』無效」。
    ⇒ 先驗上 (a) 硬剪比 (b) 搬移更有機會（(a) 有 CityGSV2 的外部先例，(b) 有我方的內部反證）。
    兩者都測是使用者 2026-09-12 的決定，但報告時必須帶上這個先驗。
    ⚠ 不要與 `elongation_prune` 同時開 —— 那會變成兩個變數。
    """

    relocate_absgrad: float = 0.0
    """★ 2026-10-09（使用者的定額 MCMC 構想）：>0 時 relocate 抽宿主也乘上 AbsGS 權重
    `probs = o * (1 + w * |g|/mean|g|)`（原本 relocate 只按 opacity 抽，absgrad 只作用在 add_new_gs）。
    不增生（add_ratio 1.0）時 absgrad 只能透過這裡起作用。需要 |g| 有在累積（absgrad_densify 或 absgrad_report > 0）。"""
    relocate_protect_absgrad: float = 0.0
    """★ 2026-10-31 重要性保護（使用者：|g| 當重要性訊號）：這段 densify 間隔累積的 |g| > 此值 x 全體平均的顆粒，
    就算 opacity 掉到死亡線以下也不在這次被 MCMC 回收（給它時間被光度梯度拉回來；0＝關）。需要 |g| 有在累積（absgrad_densify > 0）。"""
    merge_interval: int = 0
    """★ 2026-10-31 訓練中合併（使用者 10-30 的合併機制；`merge_ops.merge_step`）：增生期每這麼多步（要是 densification_interval 的倍數）
    做一次「互為最佳」兩兩合併（同平面、相鄰、不透明），合併結果寫回 i、j 併進 dead_mask 由 relocation 搬走（N 不變）。0＝關。"""
    merge_from_iter: int = 3000
    merge_max_frac: float = 0.02
    merge_frac_ramp_to: float = -1.0
    """★ 2026-11-17 合併排程（使用者「不設上限、符合條件就做，但強度一開始不要那麼高，給精修一點時間」）：> 0 時每次合併事件的額度
    從 merge_max_frac（第一次事件）線性升到這個值（窗口內最後一次事件）；>= 1＝最後幾次符合條件的互為最佳配對全併。
    搭配較早的 merge_until_iter 留時間精修。要 merge_until_iter > 0。<= 0＝關（固定額度，原行為）。"""
    """每次最多合併的對數（佔 N 的比例）"""
    merge_color_tol: float = 1.0
    """顏色（SH DC→RGB）L1 差門檻；1.0＝不看顏色（讓窗戶與窗框併成實牆，細節交給後續訓練）"""
    merge_k: int = 12
    merge_chunk: int = 1 << 19
    """merge_step 每批處理幾顆（鄰域平面擬合的批次 eigh 工作區約 4 KB／顆 => 預設 52 萬顆一批約 2 GiB）。
    結果與批次大小無關（逐顆的 3x3 eigh）；6 GB 卡用 65536（2026-11-03 本機 1M 在第一次合併 OOM）。"""
    merge_opacity: str = "union"
    """★ 2026-11-07 晚（使用者「合併能不能符合 MCMC 的算式」）：合併後 opacity 的算法。union＝1−(1−o_i)(1−o_j)（原行為；只對疊在一起的兩顆成立）；
    ★ 11-13 l2＝合併後形狀固定時讓渲染誤差最小的 o*＝<f,G_m>／<G_m,G_m>（誤差＝sin²α；`merge_ops` 檔頭）；
    mass＝不透明質量守恆 o_m·s1_m·s2_m = o_i·s1_i·s2_i + o_j·s1_j·s2_j（並排的兩顆合併後渲染不變；relocation Eq.9 的反向精神）。"""
    merge_render_eps: float = -1.0
    """>0 時：互為最佳的配對只在「合併前後渲染的相對 L2 誤差 < 這個值」時合併（`merge_ops` 檔頭）；搭配 merge_max_frac >= 1＝不設額度、讓狀態決定併多少。"""
    merge_until_iter: int = -1
    merge_as_trim: bool = False
    merge_tex_tol: float = -1.0
    """★ 2026-11-13 > 0：兩顆的 k 近鄰 DC 顏色平均絕對偏差都 < 此值才合併（只在平滑區域併；🟨 LocoADC 的局部顏色一致性約束；`merge_ops` 檔頭）。RGB [0,1] 單位。"""
    merge_line: bool = False
    """★ 2026-11-13 True＝再加線狀配對（燈桿上下段；線狀鄰域、線方向平行、面元法向同向、沿線相鄰；`merge_ops` 檔頭）。"""
    merge_line_tol: float = 0.1
    merge_px_k: float = -1.0
    """★ 2026-11-13 > 0：合併的距離門檻改用像素（`merge_ops` 檔頭 merge_px）：中心（線狀＝端點縫）在最近可見訓練相機裡相距 < 此值像素才併。
    像素長度取 px_floor 的快取（`_pxf_log`；需要 px_floor > 0）。<= 0＝原規則（1.5 x 長軸和）。"""
    """線狀鄰域判準：k 近鄰 PCA 的 λ2/λ1 < 此值（無因次）。"""
    """★ 2026-11-13（使用者「一樣用合併的門檻，分別使用合併跟 trim，結果的差別」）：True＝合併事件照同樣的規則選配對，但不合併——
    留下兩顆中不透明質量大的那顆（參數、Adam 狀態都不動），小的那顆直接刪（搭配 merge_prune＝true 時 cap 照樣扣）。
    => 與合併同顆數、同時機，只差「併成一顆」還是「刪掉一顆」。False＝原行為。"""
    """>0 時合併只在 [merge_from_iter, merge_until_iter] 內做；<=0＝不設上限（relocate 模式本來就只在增生期）。"""
    hole_fill_frac: float = 0.0
    """★ 2026-11-02 MCMC 補洞放點（使用者「排 1」：把單側不能看穿改成 MCMC 機制）。>0 時每個增生事件（densify 期、hole_fill_from_iter 之後）：
    用該步訓練視角（強制完整渲染路徑）找 A 像素（第一表面在本塊；要 metric.block_mask_dir）裡的洞（α<0.5）與看穿（渲染比單目深 1+margin 倍），
    隨機挑最多 frac×N 個，沿視線放在**單目深度**那一點：用本次的死顆粒（不夠再用 opacity<0.05 的），面元朝單目表面法向、
    大小 hole_fill_scale_px 個像素、opacity hole_fill_opacity、顏色＝GT 像素（SH 高階 0）、Adam 歸零。0＝關。
    相對梯度版（depth_see_through_*）：不拉大舊面元去蓋洞（11-02 拆項：補洞項讓海上大面元加倍、b12 低角度透空 3.3% → 8.1%），只在增生事件算（約 1% 的步）。"""
    hole_fill_from_iter: int = 1000
    hole_fill_margin: float = 0.1
    hole_fill_scale_px: float = 2.0
    hole_fill_opacity: float = 0.5
    sample_behind_price: float = 0.0
    """★ 2026-11-11 規格 2 §3 B2 落後貢獻計價進 MCMC 抽母點（新增與搬遷目標）：機率再乘 max(1 − λ·ρ, 0.01)，ρ＝這顆的貢獻落在表面後面的比例
    （renderer 在有上限圖的完整路徑步記的帳 `_trim_state["BVc"／"BVb"]`；需要 metric depth_cap_reg > 0 或 hole_fill_demand 才有上限圖）。0＝關（逐位元不變）。"""
    behind_price_evidence: float = 0.1
    behind_price_flat: float = 0.0
    """★ 11-11 >0：抽母點的計價只算躺平的顆粒（面元法向 z 分量絕對值 > 這個值；與 renderer.behind_price_flat 同義）。"""
    """證據門檻：Vc < 這個比例 × 「Vc > 0 的顆粒的 Vc 中位數」的顆粒 ρ＝0（相對量；與 renderer.behind_price_evidence 同義、預設相同）。"""
    hole_fill_demand: bool = False
    """★ 2026-11-11 規格 2 §2 需求地圖補貨（`紀錄/new_archived/規格與交接/規格2_表面補貨與落後貢獻計價_1111.md`；需要 hole_fill_frac > 0 與重編過的光柵器）。
    開的時候補洞事件那一步：metric 交出上限圖（不加 loss），光柵器交出落後權重 W(p)＝Σ T·α·[交點深度 > (1+depth_cap_margin)·先驗深度]
    ＝這個像素的顏色有多少靠「表面後面的顆粒」在撐（＝表面缺多少貨）。候選像素＝A 像素且先驗深度有效：依 W(p)＋[α<0.5 的洞] 當權重抽
    （W 全 0 且沒有洞 => 不放）；原本的「看穿」判準不用。放的位置／朝向／大小／顏色／不透明度與名額來源沿用原本（死顆粒優先、不動 cap、不刪活的不透明顆粒）。
    動機：地下層在替路面層補貨（顏色從縫漏下去由地下層接住）；課稅（深度上限）或搬走都讓路面缺貨 => 先在表面補供給。"""
    inplane_offset: float = 0.0
    """★ 2026-11-02 增生方向限制（使用者「排 2」：在牆面複製，新點只能在牆面上）。>0 時 MCMC 的新點（增生的、搬家的）
    不再疊在母點同一位置，而是在母點的面元平面內隨機方向錯開 inplane_offset × 長軸 × 漸增係數。0＝關（原 MCMC：同一點）。"""
    inplane_hold: int = 0
    """>0 時新點出生後這麼多步內，位置梯度去掉法向分量的 漸增係數 倍（只能在自己的平面內移動；Adam 動量約 10 步內跟著消失）。0＝關。
    漸增係數：inplane_ramp_from 之前 0（前期面元朝向還是亂的，鎖平面＝鎖錯方向）、inplane_ramp_until 之後 1。
    （2DGS 的 MCMC 雜訊本來就只在面元平面內：共變異法向那軸是 0；跑出牆面的是光度梯度。）"""
    inplane_ramp_from: int = 1000
    inplane_ramp_until: int = 10000
    round2_from: int = 0
    """★ 2026-11-12 規格 4 §1 兩輪流程（使用者提案：第一輪逼出不透明表面，第二輪放鬆、讓表面上長半透明顆粒補細節）。>0＝第二輪起點 S1；0＝關（逐位元不變）。
    第一輪 0 → S1：增生到 densify_until_iter、之後收割到 S1；顆數上限＝round2_cap_frac x cap_max。
    第二輪 S1 → 全長：增生期 [S1, round2_densify_until)、顆數長到 cap_max；**新顆粒的母點只能是表面顆粒**（S1 時 o > round2_surface_opacity
    且上一個 V/C 累加窗口有出力，renderer 在最後一次 trim 存 `_trim_state["Vlast"]`）或第二輪生出來的；第二輪生的顆粒整個第二輪**只准沿出生時的平面移動**
    （每步 optimizer＋MCMC 雜訊之後投影回平面，`_r2_plane_hold`；Adam 的逐軸正規化不會帶出法向位移）。
    V/C 剪枝照 densify_until_iter（只在第一輪）；合併窗口由 merge_until_iter 控制（task 腳本設成 S1）；死顆粒回收照常；熵在 metric 的 opacity_entropy_round2_*。
    為什麼：路面掉分的像素 78% 深度沒變、是紋理變差；補貨與計價都沒救回（`37` §7）=> 單層不透明單色圓片畫不出細紋理，給它「貼著表面的半透明顆粒」這條合法的路。"""
    round2_cap_frac: float = 0.7
    """第一輪（S1 之前）的顆數上限＝這個比例 x cap_max（cap 仍照 SfM 分配）。"""
    round2_densify_until: int = 0
    """第二輪增生期的結束步（task 腳本：S1 + 0.5 x (全長 − S1)）；之後回到收割（死顆粒照常刪）。"""
    round2_surface_opacity: float = 0.5
    round2_free: bool = False
    """拆因：第二輪不限母點、不限平面（只留名額與增生窗口）。預期清掉的內容會長回來。"""
    sfm_normal_init: bool = False
    """★ 2026-11-08（使用者「高處沒轉向」「用 SfM 近鄰擬平面給初始朝向」）開訓時把顆粒的面元法向轉到最近可靠 SfM 點的 k 近鄰 PCA 平面
    （`sfm_normals.SfMNormals`；有效＝在那個 SfM 點的近鄰半徑內、而且鄰域平坦 λ3/λ2 < 0.1；沒有場景單位常數）。init 的旋轉原本是隨機的。
    離線 b3（k 16）：init 有效 39%（其中立面 60%）；CityGS > 250 m 立面有效 50%、其中 77% 對齊（30k 訓練完只有 40%）。"""
    sfm_normal_snap: bool = False
    """★ 2026-11-08 同上，另外套在 MCMC 新點（增生、搬家）與訓練中合併的結果上（有效的才轉；新點本來繼承母點朝向）。"""
    sfm_normal_k: int = 16
    sfm_lock: bool = False
    """★ 2026-11-05 SfM 錨點（使用者「鎖住 SfM 位置」）。True 時，開訓時位置與可靠 SfM 點（track>=3、重投影誤差<1.5 px；
    <data.path>/sparse/0/points3D.bin）重合（<1e-5）的顆粒＝錨點：每步結束把位置還原（光度梯度、MCMC 雜訊、合併都動不了），
    不參與 relocation、補洞改用、trim、合併。opacity、大小、方向、顏色照學（可以學成透明 => 錯的 SfM 點不會變永久瑕疵）。
    參數變成非有限的錨點解除鎖定、照常搬家。dup 的抖動複本與補點不是錨點。False＝關。"""
    sea_layer_file: str = ""
    """★ 2026-11-17 規格 6 §3 錨定的海面層：起點 PLY 的海面層標記（`make_tri_dense_init.py --sea_object` 的 block_<b>_sea.npy，bool、長度＝起點列數）。
    ""＝關（逐位元相同）。開訓時（第一次 backward）由標記設定逐顆狀態 `_sea`（跟著 N 走）；列數對不上 => 中止。
    每步結束：位置還原到格心、法向固定為平面法向（面內轉角照學）、兩個尺度夾在 [sea_layer_scale_min, sea_layer_scale_max] x 鋪磚邊長；
    不透明度與顏色照學。不參與搬家／補洞／trim／合併／刪死顆粒（同 SfM 錨點的豁免），不當增生／搬家的母點。"""
    sea_layer_obj: str = ""
    """海面物件（`tools/make_sea_object.py` 的 block_<b>.npz：平面 n、c、格子原點與面內軸、鋪磚邊長 g、海面格鍵值）。sea_layer_file 與 sea_noparent 都要它。"""
    sea_layer_scale_min: float = 0.5
    sea_layer_scale_max: float = 2.0
    sea_noparent: bool = False
    """★ 2026-11-17 規格 6 §4 seanop：中心投到平面落在海面格、不是海面層、離平面超過 sea_noparent_k x 自己像素長度（px_floor 的快取）的顆粒，
    不准當增生與搬家的母點（抽樣機率設 0）。不刪、不搬。需要 sea_layer_obj、px_floor > 0。"""
    sea_noparent_k: float = 3.0
    sea_floater_h: float = -1.0
    """★ 2026-11-17 規格 6 v2 的 B（使用者「A 跟 B 都作」）：> 0 時，中心投到平面落在海面格、高出共識平面超過 sea_floater_h 倍鋪磚邊長，
    而且離最近的可靠 SfM 點超過 sea_floater_sfm 倍鋪磚邊長的不透明或半透明顆粒＝海面上方的孤立浮塊：增生期在每次增生事件併進死亡（交給 MCMC 搬家），
    增生後在 harvest_prune_dead 的節奏直接刪。鋪磚邊長＝海面物件的 g（最近可見訓練相機 16 px 的足跡），不是場景公尺。
    依據：S1 b1 那顆 123 m 高、9x6 m、離 SfM 173 m；海面上限只罰平面後面，上方沒有東西推它。要 sea_layer_obj。"""
    sea_floater_sfm: float = 10.0
    sea_fill_scale: float = 1.0
    """★ 11-18 v7：外推海面磚的尺度＝這個倍數 x 格邊長（固定）。觀測海面磚學到的尺度約 0.73～1.1 格 => v7 用 0.9。"""
    sea_floater_below: float = -1.0
    """★ 11-18 v7（使用者 viewer：暗色楔形）：海面格（含外推區）下方、低於平面 > 這個倍數 x 格邊長、離可靠 SfM > sea_floater_sfm 格的自由顆粒也收回
    （b3 v6：長 > 5 m 的平躺顆粒 58% 在水面下、暗色大顆 75% 在水面下 2～9 m，從磚縫透出來）。-1＝關。要 sea_floater_h > 0（同一個收回流程）。"""
    sea_floater_below_anywhere: bool = False
    sea_floater_excl_water: float = -1.0
    """★ 11-19（使用者「作」；前提 labrun/seafl_premise_1119.py）：> 0 時，浮塊收回的「保護用可靠 SfM」拿掉水面上的點
    （投到平面落在海面格、離水面 <= 這個倍數 x 格邊長）。原本水面上的 SfM 點（b1 2,674 個）讓水面附近的浮塊與水面下針狀面元全被保護：
    60k 新底 8 b1 現行條件收 0／237.8k m²（上方）、0／99.9k m²（水面下）；拿掉水面 SfM＋上方 1 格＋離 SfM 1 格 => 收 236.0k／99.6k。-1＝關（逐位元同原本）。"""
    """★ 11-18（使用者 viewer：v9 平視時陸地底下衝上來的白色針狀面元＝b3 9 顆、長 25～55 m、比水面低 ~17 m、高階 SH 0.39）：
    水面下的收回（sea_floater_below）不再限海面格——沿海城市最低的可見表面就是水面，低於水面 > sea_floater_below 格、
    離可靠 SfM（3D）> sea_floater_sfm 格的自由顆粒，陸地底下也收。False＝原本（只在海面格上）。"""
    sh_narrow_kappa: float = 0.0
    """★ 11-18（使用者「讓它可以猜資訊不足的部分」③）：看到的角度範圍窄的顆粒，高階 SH（視角相關顏色）往 0 收。
    每步對畫面內的顆粒累加「顆粒 -> 相機」單位向量 S 與次數 K（指數衰減 sh_narrow_decay；跟著 _PER_PARTICLE 剪／補／排序），
    集中度 R＝|S|/K（1＝都從同一方向看、0＝各方向都有；K < 2 當成 1）；w＝clamp((R − r0)/(1 − r0), 0, 1)；
    optimizer step 之後畫面內的顆粒 shs_rest *= (1 − kappa·w)（近端收縮，不靠 loss 尺度）。0＝關（逐位元不變）。
    依據：v5 b3 外推邊界的紫色、塔頂少視角 => 高階 SH 只被一兩個方向約束，換角度就跑出怪色。"""
    sh_narrow_r0: float = 0.9
    sh_narrow_decay: float = 0.999
    sh_narrow_track: bool = False
    """★ 11-18：只累加觀看方向統計、不收縮 SH（給 metric 的 normal_prior_narrow_reg 用；sh_narrow_kappa > 0 時本來就會累加）。"""
    sh_narrow_every: int = 4
    """★ 11-18 加速：每這麼多步做一次（after_backward 用光柵器的 visibility_filter，不再自己投影全部顆粒）；衰減與收縮換算成同樣的每步強度（decay^every、(1−kappa·w)^every）。"""
    sfm_track: bool = False
    """★ 2026-11-05 只追蹤、不鎖（sfm_lock 關著時才有意義）：同樣找出錨點（初始化裡的可靠 SfM 點），但不保護、不還原，
    只在 sfm 報告裡印它們的下場——被 trim 剪掉、被合併刪掉、被搬家／補洞挪走、還活著的位移與透明度。訓練行為不變。"""
    sfm_birth_radius: float = 0.0
    """★ 2026-11-05 SfM 增生限制（場景單位；0.05＝5 m）。>0 時 MCMC 抽母點（增生與搬家）時，離最近可靠 SfM 點超過此距離的
    母點，抽樣機率 × sfm_birth_eps。距離用開訓時建的距離場（塊範圍、體素 sfm_dist_voxel、誤差約半個體素）。0＝關。
    （實驗分析 27：海面浮塊幾乎全在 SfM 5 m 外，地下層 74～80% 在 5 m 內 => 這個只管浮塊；CityGS 在 b3 高處的表面 14% 在 5 m 外。）"""
    sfm_birth_eps: float = 0.01
    """離 SfM 太遠的母點的抽樣倍率。1.0＝不改抽樣、只印統計（時間軸對照用）。"""
    sfm_birth_from_iter: int = 0
    sfm_birth_until_iter: int = -1
    """sfm_birth 只在這個步數範圍內生效（-1＝不設上限）。範圍外照原 MCMC 抽樣。"""
    sfm_merge_eps: float = 1.0
    """★ 2026-11-05（使用者「合併也乘」）<1 時，訓練中合併的候選對裡有一顆離 SfM 超過 sfm_birth_radius 的，配對成本 × 此值
    => 每次的合併額度（merge_max_frac）先給偏離 SfM 的。只改「先併哪些」，不放寬同平面／相鄰／同色的條件。1＝關。"""
    sfm_vis: bool = False
    """★ 2026-11-05 SfM 視線一致性的增生限制（取代 sfm_birth_radius 的「離 SfM 多遠」；見 sfm_vis_votes）。True 時 MCMC 抽母點
    （增生與搬家）時，每個增生事件隨機抽 sfm_vis_cams 台本塊訓練相機投影：空區票 >= sfm_vis_free_min（在觀測視線上 => 浮塊），
    或有證據的相機 >= sfm_vis_behind_min 台且被擋比例 >= sfm_vis_behind_frac（一直躲在觀測到的表面後面 => 地下／內部）的母點，
    抽樣機率 × sfm_vis_eps。沒有 SfM 證據的地方（玻璃、高處立面）不受影響。容差＝sfm_vis_px 個像素足跡，沒有公尺常數。"""
    sfm_vis_px: float = 8.0
    sfm_vis_cell: int = 8
    sfm_vis_cams: int = 32
    """每個增生事件投票用幾台相機（隨機抽）；<=0＝本塊全部訓練相機（11-06：32 台證據太稀，b3／b12 地下層與海面浮塊幾乎沒動）。"""
    sfm_vis_free_min: int = 2
    sfm_vis_free_frac: float = 0.0
    """★ 11-06 v4：空區票另要求 >= 此比例 x 有證據的相機數（0＝只看 sfm_vis_free_min，＝v1～v3）。b3 實測（tools/probe/sfm_vis_diag_1106.py）：
    只要 2 票時 CityGS 模型的一般表面也有 35% 被判浮塊（899 台裡 2 台說空＝雜訊）；要求過半 => 3%。"""
    sfm_vis_rep: float = 0.0
    """★ 11-06 v4：地下票另要求「有證據的相機 >= 此比例 x 視野內相機」（證據要有代表性；0＝不要求，＝v1～v3）。
    少 SfM 的表面（玻璃、高樓立面）只有被別棟擋住的視角才有證據 => 被擋比例必然高；b3 實測 CityGS 高樓 50～200 m 有 55% 被 v3 判地下，
    它們的證據／視野中位 0.08～0.09，路面下方 0.20～0.22。"""
    sfm_vis_behind_min: int = 3
    sfm_vis_behind_frac: float = 0.9
    sfm_vis_behind_max: float = 0.0
    """★ 2026-11-08 地下票的「落後上限」（容差 sfm_vis_px 的倍數；0＝不限＝v4）。比格內最遠 SfM 點還遠這麼多倍容差的相機整台不算證據
    （看到的是別的表面，例如從大樓背面）。使用者 11-08「test 圖牆面有些地方糊」：v4 rep 0.1 把少 SfM 的牆 52.8% 判地下 => 增生被擋、
    粒子只剩 2～5 顆（CityGS 22）；K=10 => 5.6%，真地下層的檢出 48.6% -> 35.5%（見 sfm_vis_votes）。空區票比例與 noup 照舊用全部證據。"""
    sfm_vis_behind_max_above: float = -1.0
    """★ 2026-11-08 落後上限只套在「比局部地面高這麼多以上」的顆粒（場景單位；<0＝全部顆粒都套＝BM 臂）。局部地面＝2 m 格的 SfM z 10% 分位、
    再取 10 m 窗內最小值（sfm_ground_grid）；地面附近與地下照舊用全部相機（v4）。BM 臂（全部套）地下覆蓋 1.24 -> 3.25：路面下 10～30 m
    v4 判地下 91.5%、K10 1.0%。離線（scratchpad behind_cap_height_1108.py）0.05（5 m）：糊牆 5.6%、清楚牆 1.2%（同 K10），
    地下 3～10 m 89.3%、10～30 m 91.1%、地面 0.6%（同 v4）；糊牆離局部地面中位 131 m、< 5 m 的只 1%。需要 sfm_vis_behind_max > 0。"""
    sfm_vis_behind_max_above_nn: float = -1.0
    """★ 11-09 同 sfm_vis_behind_max_above，但門檻寫成「可靠 SfM 最近鄰間距中位的幾倍」（不帶場景單位；同 depth_support_sfm_radius_nn 的寫法）。
    >=0 時取代 sfm_vis_behind_max_above，局部地面格的邊長也改成 sfm_vis_ground_cell_nn 倍間距（原本寫死 2 m）。
    BH 臂（5 m）b3 牆修好（糊牆粒子 4.7 -> 11.0）、地下 1.33、時間平；只因為 5 m 是場景單位被否決。MatrixCity 間距 0.37 m => 5 m ≈ 13.6 倍。"""
    sfm_vis_ground_cell_nn: float = 6.0
    sfm_vis_side_r: float = -1.0
    """★ 2026-11-08（使用者否決 sfm_vis_behind_max_above 的 5 m：場景單位門檻）不用距離的牆面修法：判成「地下」的顆粒，
    若被擋的相機水平方位的合成長度 R >= 此值（全從同一側，例：從大樓背面看牆），而且有 SfM 證據的相機 < sfm_vis_side_rep × 畫面內相機數
    （證據稀），就不算地下。地下層從四面八方被路面擋住（R 中位 0.37～0.55）、證據比例 0.24～0.28；糊牆 R 0.65、比例 0.16。
    離線 b3（`scratchpad/wall_combo_check_1108.py`，R 0.5＋比例 0.25）：糊牆判地下 52.8 -> 12.5%、清楚牆 19.2 -> 3.0%、
    路面下 1～10 m 48.6 -> 37.6%、10～30 m 93.5 -> 80.2%（K 10 只剩 1.0%）、地面 1.0 -> 0.7%。<0＝關。兩個門檻都是無因次比例。"""
    sfm_vis_side_rep: float = 0.25

    sfm_vis_eps: float = 0.01
    sfm_vis_stream: int = 0
    """★ 2026-11-15 v5（使用者「對 v4 提出改進版、解決時間問題」；證據逐步累積的寫法同 TIDI-GS arXiv 2601.09291 的「逐顆累計有貢獻的訓練視角」）。
    > 0 時不再於每次增生／搬家事件把全部顆粒投影到本塊全部訓練相機（v4：每次 0.4～1.5 s、500～900 台）；改成每 sfm_vis_stream 步
    只用「這一步的訓練相機」投一次空區票（同 sfm_vis_votes 的判準與像素容差），逐顆累積 free／cover；事件時用累積的票判浮塊
    （free >= sfm_vis_free_min 且 free >= sfm_vis_free_frac x cover），判完把累積乘 sfm_vis_stream_decay（顆粒會移動，舊證據淡出）。
    **只投浮塊票**：地下票不算（11-08 v4 傷牆的就是地下票：少 SfM 的牆被背面相機判地下）。新增／搬家的顆粒繼承母點的累積票。
    使用者 11-15 viewer：b1 海岸外那團浮塊只有開 v4（配 lr x2）的跑次沒有。需要 sfm_vis true；不能和 sfm_vis_noup 一起開。0＝v4。"""
    sfm_vis_stream_decay: float = 0.5
    sfm_vis_stream_soft: float = 0.0
    """★ 11-15（乙，Python 部分）> 0 時 v5 不用「判到就 x sfm_vis_eps」的硬門檻，改成母點機率 x max((1 - phi)^k, sfm_vis_eps)，
    phi＝累積的浮塊票／有證據的相機數（有證據的 < 2 時 phi＝0）。k＝此值。需要 sfm_vis_stream > 0。"""
    sfm_vis_gate: bool = False
    sfm_nocon_sink_px: float = 0.0
    """★ 2026-11-15 深夜 > 0 時：深度支撐閘門每個視窗判出「完全沒有幾何約束」的顆粒（metric 的 depth_support_nocon：看得到、但從沒碰到可靠先驗也從沒碰到 SfM），
    把它們的高度上限（同 sfm_vis_noup 的 _noup_z）降到 min(上限, 現在高度) − 此值 x 像素長度（px_floor 的「最近可見訓練相機 1 px」），每步夾住 => 只能往下。
    有 SfM 或可靠深度的地方一律不動（11-14 往下沉在 b4 把陸上沒 SfM 的顆粒壓進地底；這裡陸上有可靠深度就不算）。需要 px_floor、sfm_vis_gate、depth_support_nocon。
    依據：b1 那團 100% 沒有 SfM 證據；11-14 接續 1000 步、沉 48 px x 20 次把那團 120 m 以上 768 -> 526（−32%）、高度中位 156 -> 127 m。"""
    """★ 11-15（丙）只建 SfM 觀測格（同 v4），給 metric 的 depth_support_sfm_free 用；不改抽樣（v4／v5 的壓制要另開 sfm_vis）。"""
    """v5：每次事件判完後，累積的 free／cover 乘這個倍率（0.5＝證據的半衰期是一個事件間隔）。1＝不淡出。"""
    """視線一致性判成浮塊／地下的母點的抽樣倍率；1.0＝不改抽樣、只印統計。範圍同 sfm_birth_from_iter／until_iter。"""
    sfm_vis_noup: bool = False
    """★ 2026-11-06（使用者「讓沒證據的地方不准往上長」）需要 sfm_vis。每次投票時，視野內 >= 3 台相機、但格內有 SfM 的相機 0 台的顆粒
    ＝「沒證據」：記下它當下的高度（世界 +z）當上限；之後每步（optimizer step 與 MCMC 雜訊之後）把它的 z 夾在上限以下，
    上限跟著往下走（只降不升）=> 可以往下、水平移動，不能往上。之後的投票若有了證據就解除；搬家的顆粒解除、新增的不標，等下次投票。
    依據：離線切除（tools/probe/cut_test_1106.py，b3）「沒證據」抓到海面上方浮塊的 83.5%、高樓 50～200 m 只 0.6%、地面 0；
    但直接刪掉會讓海面變黑（held-out −0.38 dB）=> 不刪，只不准往上，讓海面留在低處。沒有公尺常數、沒有高度門檻。"""
    sfm_vis_noup_inherit: bool = False
    """★ 2026-11-06 noup v2：新增與搬家的顆粒繼承母點的高度上限（原本要等下一次投票、約 150 步內可以往上飄）。
    v1 在 b3 留下的海面上方顆粒 79.7% 仍是「沒證據」=> 是在被標記前就飄高了。"""
    sfm_vis_noup_vote_every: int = 0
    sfm_noev_every: int = 0
    """★ 2026-11-13（使用者「把機制打開接在已經有的 ckpt 跑幾百步」）> 0：任何階段都每 k 步投一次視線一致性票、更新「沒證據」的高度上限
    （原本只在增生事件與增生開始前投票 => 接在收割期的 ckpt 上不會觸發）。需要 sfm_vis；配 sfm_vis_eps 1.0＝不改抽樣、只用 noup。"""
    sfm_noup_sink_px: float = 0.0
    sfm_noup_sink_min_h_px: float = 0.0
    """★ 2026-11-14 往下沉的細物保護（使用者「往下沉加劑量＋保護細物」）：> 0 時只有「離下方 SfM 表面超過這麼多個像素長度」的沒證據顆粒會往下沉，
    其餘沒證據的只不准往上。下方 SfM 表面＝可靠 SfM 在格子裡的 10% 分位高度、再取 3x3 鄰域最小（空格由鄰格的最小值往外補）；
    格子邊長＝8 x 可靠 SfM 最近鄰間距中位（同深度支撐的 SfM 豁免半徑規則；沒有公尺常數）。
    量測（11-14 新底 3 b1，tools 見 紀錄/實驗分析/38）：離下方表面的高度（像素長度）海面浮塊中位 504、路燈帶 81、車輛帶 11；
    > 200 時海面浮塊 74%、路燈帶 1%、車輛帶 0%。"""
    """★ 2026-11-13「沒證據就往下沉」（紀錄 32 列過的候選；不准往上管不到已經在高處的）：> 0 時每次投票，仍是「沒證據」的顆粒
    高度上限再往下降 此值 x 它的像素長度（最近可見訓練相機裡 1 像素的長度，px_floor 的量；沒有公尺常數）=> 一路沉到投票說「有證據」為止。"""
    """★ 2026-11-06 noup v2：增生開始前（step < densify_from_iter）每 k 步、以及第 1 步也投票標記；0＝只在增生事件投票（v1：第一次在 1,050 步）。"""
    px_floor: float = 1.0
    """★ 2026-11-07 點精靈下限（自主研究，紀錄/實驗分析/35、30）。★ 11-07 晚使用者「可以作為預設」=> 預設 1.0（原 0.0）。>0 時每步（optimizer step 之後）：長軸小於
    `px_floor x（看得到它的訓練相機裡最近的深度）/ fx`（＝在最近那台相機裡不到 px_floor 像素）的顆粒，兩個尺度都拉回這個下限。0＝關。
    只看長軸：細長筆觸（一軸次像素、一軸夠長）沿長軸仍走 ray-splat 分支、拿得到尺度梯度，不是吸收態；兩軸都夾的話
    CityGS b3 會有 39.9% 不透明顆粒被改，只看長軸 2.6%（我方 30k 28.7%，幾乎全是點精靈）。
    病因（程式碼：backward.cu 的 `rho3d <= rho2d` 分支）：2DGS 的螢幕低通濾波（FilterSize 0.707 px）讓尺度 -> 0 的顆粒仍畫成約 1 px 的點，
    但走濾波分支時梯度只回到螢幕中心、尺度與旋轉拿不到任何光度梯度；scale_reg（L1）＋Adam 則每步固定往下推
    => 一旦小於濾波就回不來（吸收態），而且不透明（熵把 o 推到 1）=> MCMC 不當它死掉、永遠不回收。
    量測（b3 本機）：不透明顆粒的點精靈比例 30k 26.3%、60k 16.0%、前段低解析度 67.9%、CityGS 0.0%；地面層 58.9%、車輛帶 71.8%、路燈帶 65.6%；
    跟地面覆蓋、低角度破洞、區塊 F1 同排序。從空拍訓練距離看是一個像素，viewer 拉近／低角度就只剩一個點（路燈、車消失、地面透空）。
    🟨 借用改造自 Mip-Splatting 的 3D 平滑濾波（用可見訓練相機的最高取樣率限制最小尺寸）；這裡是硬下限、不改渲染器。單位是像素，沒有公尺常數。"""
    px_floor_mode: str = "inflate"
    """★ 2026-11-14 點精靈的處理（使用者 11-13「撐大嗎，為啥不刪掉或者使用我們的合併機制併起來」、11-14「排點精靈刪除／吸收臂」）：
      inflate（預設＝原行為，逐位元不變）：每步把長軸不到下限的顆粒撐到下限。
      delete：不撐；每 px_sprite_interval 步（densify_from_iter 起）把當下的點精靈全部判死——增生期壓成 o≈0 交給 MCMC 搬家回收，收割期直接刪。
      absorb：同 delete，但判死前先用 merge_ops.absorb_step 併進同平面、顏色相近的最佳鄰居（吸收者的面積與顏色變大、Adam 重設），找不到鄰居的照樣判死。
    點精靈的定義不變（長軸 < px_floor 個像素長度，最近可見訓練相機、目前的訓練解析度）；沒有公尺常數。"""
    px_sprite_interval: int = 500
    px_sprite_full_res_only: bool = False
    """★ 2026-11-14 刪除／吸收只在全解析度（訓練解析度倍率 1.0）時做，低解析度期照常撐大（使用者 11-14「排」）。
    原因：點精靈用「目前訓練解析度的像素」判；x0.5 期一個像素是全解析度的 2 倍 => 第 1,000 步的刪除臂一次判掉 82% 的顆粒（全解析度期每次只有約 1.3%）。"""
    """px_floor_mode＝delete／absorb 時每幾步處理一次。"""
    px_floor_interval: int = 1000
    cap_res_stage: float = 0.0
    """★ 11-28 使用者「把一些 cap 額度先不給模型、跟著解析度分段放」（DashGaussian Eq. 4–5 顆數跟著解析度長的改造）：
    > 0 時，多出來的額度（cap_max − 起點顆數）只放出 min(1, (訓練解析度倍率 / 此值)^2) 的比例（像素數比例）。
    此值＝放滿額度的解析度；增生在 densify_until（70%）停，三段低解析度的 0.75 倍段（50～75%）涵蓋它 => 0.75。
    lres3：0.35 倍 => 22%、0.5 倍 => 44%、0.75 倍以上 => 100%。起點顆數＝第一次 after_backward 時的 N。0＝原行為。"""
    """（11-07 晚預設 50 => 1000＝v2 實測用的值）px_floor 的「最近可見深度」每幾步全量重算一次；中間用快取。新增與搬家的顆粒繼承母點的下限（11-07 v2：原本顆數一變就重算，
    增生期每 100 步一次、每次 0.4～0.7 s => 30k 多 9%）；剪枝、排序跟著 _PER_PARTICLE 走；補洞放的顆粒 -inf（不夾）到下次重算。"""
    sfm_dist_voxel: float = 0.01
    """SfM 距離場的體素邊長（場景單位；0.01＝1 m）。塊太大時自動放大到總體素 <= 1.5 億。"""
    sfm_report_interval: int = 1500
    """sfm_* 任一開著時，每這麼多步印一次：錨點存活／死亡、不透明顆粒在 SfM r 外的數量。0＝不印。"""
    price_lambda: float = 0.0
    """★ 2026-11-05 定價自決容量（使用者 11-05：自適應 cap 不能靠探針跑次與既有結果，要通用、更省）。>0 時開。
    每塊用自己訓練中累加的 V/C（累加式 trim 本來就在算，零額外成本）決定要多少顆：
      n_ok  = #{出生滿 price_probation 步、這段有被看到、這輪不剪、且 V/C >= price_lambda} + #{還不知道的（剛出生或這段沒被看到）}
      cap_t = clip(n_ok / price_headroom, price_cap_min, cap_max)        cap_max 變成硬體上限
    MCMC 補點上限改跟 cap_t（不再一律補滿 cap_max）。λ 是「每單位渲染成本的最低價值」（V/C 無單位），各塊共用、固定不調
    => 各塊互不相干（實驗分析/14 §3.3：價格固定時共享問題完全解耦），不需要探針跑次。需要 renderer.trim_running_vc。"""
    price_probation: int = 500
    """新出生（增生／搬家）的顆粒這麼多步內不算價值（還沒學好），當作「還不知道」。"""
    price_headroom: float = 0.9
    """cap_t = n_ok / headroom：留給新生顆粒試用的空間（同 cap 只交付約 90% 的慣例）。"""
    price_cap_min: int = 200000
    price_cap_init: int = 0
    """>0 => 價格還沒開始決定之前（price_from_iter 以前）的容量；0＝直接用 cap_max（硬體上限）。
    cap_max 當硬體上限設得比平常高時要給，否則前幾千步會一路長到硬體上限。"""
    price_from_iter: int = 3000
    """從這一步之後的 trim 才用價格決定 cap（更早的 V/C 還不穩）。"""
    price_stop_tol: float = 0.0
    """>0 時開「容量收斂就提早結束增生」：price_stop_from 之後，連續 price_stop_patience 次 trim 的 cap_t 相對變動都 < tol
    => 把 densify_until_iter 改成這一步（增生、搬家、trim、V/C 累加、absgrad 累加、補洞事件一起結束，進入較快的後半）。"""
    price_stop_from: int = 6000
    price_stop_patience: int = 3
    occl_recycle_min: int = 0
    """★ 2026-11-02 遮擋回收（使用者「延後的都排」：地底塊）。>0 時每個增生事件（densify 期、occl_from_iter 之後）用該步訓練視角（完整路徑）看每顆中心：
    在不透明表面（該像素 α>0.95）後方超過 occl_margin（相對深度）記「被擋」；其餘看得到的情況（在表面上、前方、或在半透明表面後方＝可能透出來）記「可見」。
    被擋 >= 此值、且從沒「可見」過的顆粒併進 dead_mask 交給 relocation（搬去需要的地方；開了 hole_fill 就先拿去補洞）。
    用模型自己的深度：這是遮擋判斷，不是浮塊判斷，不會循環。0＝關。
    （實驗分析 18：馬路一半靠地底面元撐、拿掉就透明 => 地底塊是因為路面有洞才被看到；要先補洞，路面不透明後它們才會被判「被擋」。）"""
    occl_margin: float = 0.03
    occl_from_iter: int = 3000
    merge_prune: bool = False
    """★ 2026-11-02（使用者：合併完就減少點數）：True＝合併掉的 j 直接刪掉（N 減少），不交給 relocation 搬走；
    增生期同時把 cap 扣掉同樣顆數（`_cap_cut`），否則 MCMC 增生會在下幾個事件補回來。
    True 時增生期結束後（收割期）也照 merge_interval 合併（實驗「只在後半合併」用 merge_from_iter > densify_until_iter）。"""
    merge_vis_under: bool = False
    """★ 2026-11-10（使用者「把 v4 的機制融到合併機制，尤其是判準」）每次合併事件（merge_interval，合併窗口內）用本塊**全部**訓練相機投一次
    SfM 視線一致性票，判準同 sfm_vis（`_sfm_vis_classify`：有證據的相機 >= sfm_vis_behind_min 台、被擋比例 >= sfm_vis_behind_frac、
    證據比例 >= sfm_vis_rep；設了 sfm_vis_behind_max＋sfm_vis_behind_max_above_nn 就套 BH），判成地下的顆粒：增生期併進 dead_mask 交給
    relocation（搬去表面，N 照舊＝SfM 分配的 cap；v4 在 3000～6000 步每次判地下 20～33%，扣 cap 會讓顆數由判準決定），收割期（merge_prune）直接刪。
    浮塊票不動。不開 sfm_vis（每個增生事件投票＋壓母點機率 => 少 SfM 的牆被判地下、增生被擋而餓死；拿掉 v4 是 11-10 新基準）。
    投票次數＝合併事件數（30k 約 17 次 vs v4 約 93 次）。需要 merge_interval > 0。"""
    merge_vis_under_harvest: bool = True
    """merge_vis_under 第二版開關（11-10 v1 三塊：地下層 −65～78%、F1 b1／b3 +.03，但換塊 PSNR −0.14／−0.21／−0.05、b4 LPIPS +.010）。
    False＝只在增生期搬（relocation），收割期不投票、不刪（v1 收割期刪 b4 7.3 萬顆、塊內顆數 −14%）。"""
    merge_vis_under_ground: bool = False
    """True＝只動貼地或地面以下的顆粒（離局部 SfM 地面 <= sfm_vis_behind_max_above_nn 倍 SfM 間距；地面格同 BH），
    離地更高的（牆後、樓內、玻璃後的反射）一律不動。對準「路面在地底下」這個問題本身。需要 sfm_vis_behind_max > 0＋sfm_vis_behind_max_above_nn >= 0。"""



    absgrad_densify: float = 0.0
    """>0 時把 AbsGS 的 `|g|` 當**增生取樣權重**：`probs *= (1 + w * |g|/mean|g|)`。
    需要光柵器以 `ABSGRAD 1` 編譯（`|g|` 累加在 `viewspace_points.grad[:,2]`）。

    為什麼是這個而不是 `vpc_prune_frac`（§11.34）：後者把 mask 併進 `dead_mask` ⇒ 走
    relocation，把粒子丟到隨機宿主、毀掉它原本在做的事，實測 -2.34 dB。**診斷支持的是
    「決定往哪裡增生（改變集合）」，不是「把既有粒子搬走（破壞集合）」。**

    為什麼相信有空間（§11.30）：我方誤差分數的 `ceiling(top5%)/mean` 只有 **1.22**
    （完美取樣器也只能看到 1.22 倍平均誤差 ⇒ 沒東西可賺，`egd` 也確實無效），
    但 `|g|` 的同一個量是 **16.68**，是它的 13 倍；且 `|g|` 的 top10% 與 opacity 只重疊
    4.4~20.6%（隨機是 10%）⇒ 選的是幾乎不相干的一批 ⇒ **換訊號會換掉增生位置**。
    到 step 600 時 opacity 取樣只吃到 2.76/16.68 = 17%，還有 6 倍空間。"""

    cost_add_densify: float = 0.0
    """**加法式**的成本感知增生：`probs *= (1 + |w| * ŝ)`，ŝ = 訊號/其均值。

    w > 0 => 訊號 = **1/c**（偏好便宜，我方命題）／ w < 0 => 訊號 = **c**（偏好貴，Taming）。
    `c` 取自 trim pass 的 `num_covered_pixels`（**精確**渲染成本，每視角平均），
    而不是 `cost_aware_densify` 用的 `_max_radii2D²` 代理。

    為什麼要有這個旗標（研究總覽 §11.108/§11.109）：
    ```
    冪次式 cost_aware_densify   動態範圍 **300x**   兩個符號都輸（-4.8sd / -11.6sd）
    加法式 absgrad_densify      動態範圍  ~26x      **贏**（現行最佳的一部分）
    且冪次式吃的代理把離散度**誇大 66%**（ceiling 15.26x vs 精確 9.19x）
    ```
    ⇒ 疑點在**形式與強度**，不在訊號本身。本旗標把兩者都換掉。
    ★ 建議值 **2.278**：令 `1 + w*ceiling(1/c)` = 25.8，與 absgrad 同動態範圍
      （`tools/cost_proxy_quality.py` 實測 ceiling(1/ĉ) = 10.89x）。
    ⚠ 需要 trim 開著（精確 c 從那裡來）且 `densify_from_iter` 晚於第一次 trim。
      拿不到訊號時會**大聲印警告**，不會靜默 no-op（§11.101 的教訓）。"""

    cost_add_running: bool = False
    """★ 2026-11-27：`cost_add_densify` 的成本改讀 renderer 訓練中累加的 C（窗口內的覆蓋數總和）。
    原本讀週期剪枝那趟算好的 `_exact_cost`，但 10-16 起剪枝改成訓練中累加、那趟已經不存在 => 開了也拿不到訊號。
    窗口內沒被看到（C = 0）的顆粒給 ŝ = 1（中性）。需要 renderer.trim_running_vc。"""

    cost_aware_densify: float = 0.0

    densify_blind_report: bool = False
    """`[densify-blind]` 診斷（每個 densify 事件印一次「opacity 取樣看到的誤差 / 全體平均」）。

    ⚠ 開啟它會連帶讓 `_accumulate_error_score` **每一步**執行（全幅 avg_pool2d + N x 3 投影）。
    2026-09-05 前這個累積是**無守衛**的 ⇒ 現行配方（三個真正的消費者全為 0）下純屬浪費。
    預設 False：訓練行為完全不變，只是少一行 log。"""

    noise_gate_eps: float = 0.0
    """>0 時，MCMC 位置噪音**只對 `op_sigmoid(1-o) > eps` 的粒子計算**（稀疏化）。

    為什麼可以（2026-09-05 實測，`agd2_b12` 的 14999/29999/60000 三個 ckpt）：
    噪音 = `cov @ (randn * gate * noise_lr * lr)`，而 `gate = sigmoid(100*(0.005-o))`
    對高 opacity 粒子本來就 ~0 —— 我們只是把「算出一個約等於 0 的位移」換成「不算」。
    ```
    eps      可跳過比例（14999/29999/60000）
    1e-4        40.2% / 53.8% / 62.6%
    1e-3        47.6% / 62.8% / **69.0%**
    ```
    安全性用**相對自身尺寸**判定（不可用「相對 Adam 步長」—— 被跳過的多半梯度趨近 0，
    比值必然爆掉，那是判準選錯不是機制有問題）：
    eps=1e-3 時被跳過者每步位移 <= `scale^2 * noise_lr * lr * eps` = 4.15e-8，
    60,000 步隨機遊走累積 sqrt(60000)*4.15e-8 = 1.0e-5 = **自身尺寸的 0.15%**。

    成本：`_add_xyz_noise` 實測 **59.4 ms/step**（總 602 ms 的 9.9%，`tools/step_breakdown.py`），
    成本來自 `compute_cov_3d(N)` + `randn_like(N,3)` + `bmm(N,3,3)` —— 全對整個族群做。
    ⚠ 非位元等價（RNG 串流不同），需要端到端驗分數。
    ⚠ 與 `fast_noise` 互補：那個是代數改寫（不 materialize N x 3 x 3），這個是減少 N。"""

    pxf_linear: bool = False
    """★ 2026-11-21 純數學化簡 #11（紀錄/實驗分析/39；tools/probe/pxfloor_time_1121.py）：px_floor 下限的重算線性化＋解析度改變不重算。
    ① 可見性 0 <= u < W、0 <= v < H、z > 0 乘上 z > 0 之後都是 (X, 1) 的線性函數（u·z、(W − u)·z、v·z、(H − v)·z、z），值 z/fx 也是 =>
       每顆 x 每台相機的投影＋除法換成一次 [n, 4] @ [4, 5K] 的矩陣乘＋比較（FP32、不用 TF32）。
       本機 b2（143 萬顆、1009 台相機）1650 -> 595 ms；可見與否 0 顆不同、值差 ≤ 9.5e-7（log 空間）。
    ② fl = log(kappa·q / res)，res 只是加法常數 => 解析度改變時 fl += log(res_old) − log(res_new)（精確），不必重投影（三段低解析度省 3 次全量重算）。
    預設關。"""

    noise_math: bool = False
    """★ 2026-11-21 純數學化簡 #4＋#5（紀錄/實驗分析/39；微基準 tools/probe/noise_bench_1121.py）。需 `noise_gate_eps` > 0，取代 `fast_noise` 那條路徑：
    ① 閘門 sigmoid(100(0.005 − σ(x))) > eps 是 opacity 的單調函數 => 直接比原始參數 x < logit(0.005 − logit(eps)/100)（eps=1e-3 時 −2.526），不必對全部 N 算兩次 sigmoid；
    ② v 是等向高斯 => R^T v 與 v 同分布 => R (s^2 ⊙ (R^T v)) 與 s1^2 v1 t1 + s2^2 v2 t2 同分布（t1, t2＝R 的前兩欄、第三個尺度是 0）：
       只取兩個常態亂數、只從四元數算兩欄、不必兩次 bmm。同分布（共變異數都是 R S^4 R^T），不是逐樣本相同（RNG 串流不同 ≈ 換種子）。
    本機（b2 1.43M 顆、會動的 1.04%）：0.84 -> 0.31 ms／步。仍有一次 nonzero 的 GPU->CPU 同步（無子集的寫法要對全部 N 算、5.6 ms，不划算）。預設關。"""

    fast_noise: bool = False
    """MCMC noise 的等價改寫：`cov @ v = R S S^T R^T v = R (s^2 * (R^T v))`
    （`compute_cov_3d` 明文是 `(RS)(RS)^T`，S 對角 ⇒ 不必 materialize N x 3 x 3）。

    **實測（`agd2_b12` 60k ckpt，N=2.34M，CUDA event）**：57.47 -> 31.98 ms，
    省 44.4%（1.80x）⇒ 對每步 602 ms 只佔 **4.2%**。
    ⚠ **非位元級相同**：最大絕對差 9.5e-07，但**最大相對差 25%**（小值上的浮點抵消）。
      作用對象是**隨機**噪音項，統計上應無影響，但無法證明 ⇒ 預設關閉。
    ⚠ **4.2% 低於跨跑次 wall-time 的 5% 噪音底**（§11.64）⇒ 單獨投 9.6h 驗證不划算；
      規劃是等要跑 25 塊時再開（4.2% x 25 = 省約 10 小時，那時才值得驗）。
    """

    ac_densify: float = 0.0
    """★ **顯性高頻觸發**的增生取樣（2026-09-04，梯度盲區確認後的第一個機制）。

    `probs = opacity * (1 + w * AC/mean(AC))`，其中 `AC` = 該顆投影位置所在 tile 的
    **殘差高頻能量**（tile 內殘差的標準差），而**不是** `err_guided_densify` 用的
    `|render-gt|` 池化平均（那是 DC 誤差，天花板只有 1.22x）。

    **為什麼是這個訊號**（§11.80，實測）：失敗區的高頻殘差多 **86%**，
    但位置梯度只有 **41%** ⇒ **每單位殘差的訊號少 4.6 倍**；而且這個盲區
    **在 step 1,499 就存在**（那時失敗區殘差還比成功區低）⇒ **盲區是原因不是結果**。
    數學上：DC 擬合完後殘差是零均值高頻振盪，而 `d(alpha)/d(mu)` 在 footprint 上是
    平滑奇函數 ⇒ 兩者求和正負抵消 ⇒ `|g_mu| > tau` 永不觸發。

    ⇒ **繞過被抵消的梯度通道，直接用高頻殘差當觸發訊號。**
    ⚠ 這與已否證的十次密度控制介入**不同類**：那些調的是「往哪裡分配」，
      而**訊號本身是死的**；本旗標換的是**觸發訊號**。
    ⚠ 動手前先量天花板（`tools/grad_blindspot.py` 會印）——這是 `absgrad` 成功的關鍵步驟。
    """

    ac_shrink: float = 0.0
    """★ 對高 AC 殘差的粒子**直接縮小尺度**（0=關；0.5 = 尺度乘 0.5）。

    **為什麼需要這個、而 `ac_densify` 不夠**（§11.82 實測）：
    `ac_densify` 走 MCMC 的 `probs` 取樣，實測**幾乎沒有搬動族群**
    （失敗區的高斯/像素 0.62 -> 0.64，+3%；半徑與 opacity 完全不變）
    ⇒ 那個實驗檢驗的是「太弱的介入」，不是機制本身。
    原因可算：AC 天花板只有 2.83x，w=1 時最大加權 3.83x，而每次事件搬動的粒子本就少。

    **本旗標繞過取樣瓶頸，直接作用在成因上**：梯度抵消的程度取決於
    **footprint 相對於殘差空間頻率的大小** —— 把 footprint 縮小就能脫離盲區。
    這是 Gemini 原提案的另一半（我先前只實作了「往那裡增生」）。

    ⚠ 與 `err_unlock_frac` 同構（那個壓 opacity，這個壓 scale），都是**直接改參數**。
    ⚠ 風險：MCMC 的 Eq.9 假設 relocation 的子代共位；本旗標不動位置只動尺度，
      不破壞該假設，但會讓被縮小的粒子暫時解釋不了原本的區域（由最佳化補回）。
    """

    ac_shrink_frac: float = 0.05
    """每次 densify 事件，對 AC 分數最高的這個比例做縮小。"""

    ac_shrink_target_px: float = 10.0
    """⛔ **本機制已退役（2026-09-04，研究總覽 §11.91），預設 `ac_shrink=0` 不會觸發。**
    O0 oracle 把失敗 tile 從 corr 0.273 拉到 0.850，過程中**粒子半徑比值 1.019**
    （沒變小，反而微幅變大）、opacity 比值 1.001 ⇒ **解不在 scale 上**。
    程式碼保留是因為冪等目標的寫法本身是對的（§11.85），但**不要再拿它做實驗**。

    以下為原始說明。縮到的**目標投影半徑**（像素）。`scale = target_px * z / (3*fx)`，且只縮不放。

    ⚠ 這取代了「反覆乘 0.5」——後者在兩個版本上都塌陷（見實作處的註解）。
    本式**冪等**：套用兩次與一次相同 ⇒ 不累積、不需要下限。

    ★ 10.0 是**實測**出來的，不是猜的（`tools/radius_cliff.py`，研究總覽 §11.88）：
    ```
       半徑 px        corr 中位
       0.00~ 9.30      0.980
       9.30~12.25      0.980
      12.25~15.87      0.732   <- 懸崖（最大跌幅 = 全距的 49.5%，均勻只會是 14%）
    ```
    ⛔ **我最初設的是 2.0，那是憑空的**：失敗/成功區的半徑實測只差 1.18x
    （20.73 vs 17.51 px），縮到 2px 等於對一個差 18% 的變數做 10x 介入
    ＝破壞集合（§11.34 實測 −2.34 dB）。10.0 落在 corr 仍為 0.980 的箱內且留有餘裕。"""

    harvest_relocate: bool = False
    harvest_prune_dead: bool = True
    """★ 2026-11-07（使用者「直接設成預設」）：增生結束後每 harvest_prune_dead_interval 步刪掉 MCMC 判死的顆粒（o <= min_opacity）。
    增生停了 MCMC 就不再回收它們，熵切雙向後把 o < 0.5 的一路推向 0 => 一直躺到結束（b3 30k：5.5 萬顆、7.6%）。
    離線刪掉 V＝0（α < 1/255）的那批：held-out、F1 一位不差（`紀錄/實驗分析/31` §4.6）；`o < 0.005` 與 `o <= 1/255` 選到同一批（比 0.995，v1 §11.61）。
    harvest_relocate 開著時不刪（交給它搬家）。False＝舊行為。"""
    harvest_prune_dead_interval: int = 500
    """★ 收割期回收（使用者 2026-09-01 提案）：`densify_until_iter` 之後**繼續 relocation
    但不成長**（只搬死粒子到 `probs` 抽中的宿主，不呼叫 `add_new_gs`）⇒ N 不變、不動 cap/VRAM。

    動機（§11.61/§11.62）：收割期的 opacity 兩極化持續製造死粒子（判死 3.77% -> 15.03%），
    而回收路徑在 `:487` early-return ⇒ 最終 2.34M 顆裡約 351,500 顆躺著不做事。

    ⚠ **與已知淨負的 churn 是同一個操作**（`notrim2` 的 27,700 步純 churn，§11.26）。
    差別在**送去哪裡**：那時 `probs = opacity`（盲目），現在是 `o*(1+w|g|/mean|g|)`
    ⇒ 送到「梯度說缺細節的地方」，而那是唯一跨塊驗證過有效的機制（w=2 為峰值）。
    ⚠ 成本在**目的地**：`relocate_gs` 會 reset 宿主的 Adam 動量（MCMC 論文 §3.4），
    而收割期的宿主正是在收斂最終外觀的那些 —— 這就是 churn 淨負的具體機制。
    ⚠ 強度小：死亡累積 0.375pp/1000 步 x `densification_interval` 150
    ⇒ 每次事件僅擾動約 **0.056%** 的族群（notrim2 的 churn 遠比這密集）。
    """

    cost_budget: float = 0.0
    """★ 成本預算（§11.60）。>0 時把族群的生長條件從**顆數** `N <= cap_max`
    換成**渲染成本** `max_view Σ_i (2r_i/16)^2 <= cost_budget`。

    依據（`agd2_b12` 軌跡實測，五個 ckpt）：`B/N` 在 7.21~15.98 之間變動（2.2 倍）；
    **15k -> 30k 顆數 +98% 而成本只 +9.4%** ⇒ 模型在 step 15k 就付掉最終渲染成本的 91%，
    卻只用了最終顆數的 56% ⇒ `cap_max` 對「貴的前半」與「幾乎免費的後半」收一樣的價。

    ⚠ **`cap_max` 仍然生效，且必須保留**：VRAM = 逐顆儲存（M*F*4 bytes/顆，只看 N）
    ＋ binning（gamma*tau，只看成本）。本旗標只約束後者，前者仍需顆數上限防 OOM。
    ⇒ 實驗時把 `cap_max` 設高當安全閥，讓 `cost_budget` 成為實際綁住的約束。

    ⚠ 單位與 `tools/cost_budget_probe.py` 的 B **同定義但不同實作路徑**（光柵器 radii
    vs 解析投影）⇒ **不可直接沿用探針的 23.1M**，先用 `cost_budget_report` 短跑標定。
    """

    exact_tile_cost: bool = False
    """★ 2026-09-21：用**光柵器回傳的逐顆 tile 數**當成本，取代 `radii^2` / `Σ(2r/16)^2` 代理。

    代理有三重誤差：假設外接盒是**正方形**、忽略 **tile 量化**（半徑 3px 的顆粒算出 0.14 個
    tile，實際碰 1~4 個）、忽略**螢幕裁切**（`getRect` 會夾到格線範圍，公式不會）。
    本機實測（b6 @21,920，N=1.85M，30 台相機）：
        精確 Σtiles 158,437,005 vs 代理 212,373,630 = **1.340 倍**
        逐視角比值 中位 1.319、**最小 0.852、最大 3.356**、標準差 0.4605
    ⇒ 重點不是「高估 34%」（常數偏差可以靠重新標定預算吸收），而是它**隨視角跳 0.85~3.36 倍**。
      而 `cost_budget` 的閘門正是取**最壞視角**觸發的 => 誤差最大的視角主導了閘門。
      這與「訓練中打印與離線工具差 1.5 倍、跨路徑不可比」是同一件事。

    ⚠⚠ **單位會變**：`cost_budget` 先前標定出來的數值是**代理單位**的，開了這個旗標之後
      同一個數字代表不同的量 => **必須重新標定**（開啟時會印出兩種單位的當期值供換算）。
    ⚠ 需要光柵器回傳 `tiles`（2026-09-21 起）。拿不到會**印警告並退回代理**，不會靜默。
    ⚠ 成本訊號與外接盒耦合：`tiles` 的值取決於 `EXACT_CONIC_AABB` 開不開。"""

    cost_budget_report: int = 0
    """>0 時每 N 步印出線上量到的 `Load`（不改變任何行為），用來標定 `cost_budget`。"""

    churn_report: bool = False
    """（2026-09-14，純打印、不改任何行為）每個 densify 事件印一行 `[churn]`：
    事件前顆數、被 relocate 的 dead 數、新增數、事件後顆數。
    用途：驗「前期寬鬆的預算會不會造成中期 churn」之前，先要量得到 churn。"""

    cost_budget_stat: str = "max"
    """（2026-09-14）閘門比較的統計量：`max`＝區間最壞視角（原行為）／`mean`＝區間平均。
    b6 基準實測 最大/平均 中位 1.72、最高 11.2 倍 => 最大值被少數視角主宰，而**平均與離線工具對得上**。"""

    cost_budget_ref_csv: str = ""
    """（2026-09-14）相對預算：`B(t) = rho(t) x Load_ref(t)`，Load_ref 取自參考跑次（`refrep` 臂）的
    `step,load_mean` CSV（例：`logs/refrep_b6_traj.csv`）。設了它就一律用**平均**判斷，`cost_budget` 常數被忽略。"""

    cost_budget_ratio_start: float = 1.0
    """相對預算在增生期起點（densify_from_iter）的 rho。"""

    cost_budget_ratio_end: float = 1.0
    """相對預算在增生期終點（densify_until_iter）的 rho；中間線性內插。
    start > end＝前鬆後緊（使用者假設一）；start < end＝前緊後鬆（假設二）；相等＝固定比例。"""
    """>0 時按渲染成本折扣增生取樣權重：`probs /= (c/median(c))^w`，`c` = 區間內最大螢幕半徑^2。

    論文命題的直接實作：**既有方法用顆數計價，我方用渲染成本計價**。MCMC 分裂會讓子代
    繼承父代的尺度 ⇒ 抽到大足跡的父代就是在製造大足跡的子代。折扣它 = 讓新增的質量
    往便宜的地方去。前提量測（§11.28）：`rho(v,c)=+0.127` ⇒ v 與 c 幾乎不相關
    ⇒ **選擇有自由度**（退化定理的前提在當前資料上不成立）。

    ⚠ 與 `absgrad_densify` 可獨立開關；同時開就是 `probs ~ o * (1+w*g) / c^w'`
      ＝「每單位渲染成本的預期誤差下降」的貪婪規則。**先各自單獨測，別一次開兩個。**"""

    absgrad_report: int = 0
    """>0 時，每這麼多步報告一次 AbsGS 絕對值位置梯度的統計（**只讀，不改變任何行為**）。

    需要光柵器以 `ABSGRAD 1` 編譯（`cuda_rasterizer/auxiliary.h`）：它把
    `|dL_ds.x| + |dL_ds.y|` 累加進 `dL_dmean2D.z`，該分量從未進入梯度鏈
    ⇒ 渲染與梯度逐位元不變。Python 端在 `viewspace_points.grad[:, 2]`。

    為什麼要先報告而不是直接拿來用（2026-08-25）：AbsGS（arXiv 2404.10484 §3.2）證明
    有符號的位置梯度會因梯度碰撞而低估過度重建的大粒子，但**那是在 3DGS 上證的**。
    在動用它之前要先回答一個決策相關的問題：**這個訊號排出來的名次，跟 MCMC 現在用的
    `probs = opacity` 有沒有實質差別？** 若前 10% 幾乎重疊，整條線就沒有意義，
    不管碰撞是否存在。所以報告的是 Spearman rho 與 top-k 重疊率，不是碰撞比。

    ⚠ 2DGS 的 viewspace 梯度 (`.x`/`.y`) **不是** 3DGS 的對應物：`dL_dmean2D` 只在
    `rho3d > rho2d`（次像素 fallback）分支被寫，解析良好的粒子恆為 0。
    天真移植 3DGS 的梯度式 densify 到 2DGS 只會看到次像素 splat。"""

    morton_reorder_interval: int = 0
    """>0 時（2026-10-24，Faster-GS／LiteGS 的 Morton 重排）：densify 事件結束時，若 step 是它的倍數、或這是最後一個 densify 事件，
    把所有逐顆狀態依中心的 Morton（Z 序）碼重排 => 同一 tile 的顆粒在記憶體中相鄰（L2 命中率）。0＝關。
    搬的狀態：參數＋Adam 的 m／v（`prune_properties` 收 index）、`gaussian_model._trim_state`（累加式 V/C 等）、`_absgrad_accum`；
    其餘視窗（`_max_radii2D` 等）在同一處已清空。trim 的剪枝用布林遮罩、保序 => 最後一次重排後順序在收割期不再變。
    第一次觸發時自檢：同一相機重排前後的渲染差（應為 0 或浮點等級），並印出搬了哪些狀態。"""

    freeze_opacity_after_densify: bool = False
    """RTG-style harvest-phase opacity freeze: once global_step >= densify_until_iter,
    zero out opacity grads every step (Adam skips None-grad params entirely). Rationale:
    after densification stops, relocation is off so MCMC no longer needs the opacity
    death-channel, yet the metric's opacity L1 keeps shrinking opacities (arm A lost
    100k points to the end trim, 1.0M -> 0.90M). This tests whether that pressure is
    pure attrition or a needed regularizer during the harvest/settle phase."""

    def instantiate(self, *args, **kwargs) -> DensityControllerImpl:
        assert self.cap_max > 0, "cap_max must > 0"
        return MCMC2DGSDensityControllerImpl(self)


class MCMC2DGSDensityControllerImpl(MCMCDensityControllerImpl):
    config: MCMC2DGSDensityController

    def setup(self, stage: str, pl_module: LightningModule) -> None:
        # Call the grandparent directly to bypass MCMCDensityControllerImpl.setup, which
        # (a) only registers the noise hook for from-scratch init and (b) clobbers
        # opacities/scales (destroying the alpha=0.99 depth-init prior).
        DensityControllerImpl.setup(self, stage, pl_module)
        # Keep a NON-tracked handle for the value-per-cost multi-view pass. A plain
        # attribute would make nn.Module register pl_module as a child of this
        # controller (which is itself pl_module's child) -> infinite recursion in
        # module.apply (RecursionError at .to(device), hit 2026-07-25). object.__setattr__
        # bypasses nn.Module.__setattr__, and a weakref avoids the reference cycle.
        import weakref
        object.__setattr__(self, "_pl_ref", weakref.ref(pl_module))

        N_max = self.config.N_max
        binoms = torch.zeros((N_max, N_max), dtype=torch.float, device=pl_module.device)
        for n in range(N_max):
            for k in range(n + 1):
                binoms[n, k] = math.comb(n, k)
        self.register_buffer("binoms", binoms, persistent=False)

        if stage == "fit" and (bool(getattr(self.config, "sfm_normal_init", False)) or bool(getattr(self.config, "sfm_normal_snap", False))):
            self._sfmn_setup(pl_module)
        if stage == "fit":
            # Only do MCMC's opacity/scale reset when there is NO prior to preserve.
            if pl_module.hparams["initialize_from"] is None:
                self._opacities_and_scales_initialization(pl_module.gaussian_model)
            # Register the xyz-noise hook regardless of initialize_from.
            pl_module.on_train_batch_end_hooks.append(self._add_xyz_noise)
            if bool(getattr(self.config, "sfm_lock", False)):
                pl_module.on_train_batch_end_hooks.append(self._sfm_restore)   # 排在雜訊之後 => 錨點連雜訊也還原
            if float(getattr(self.config, "sfm_nocon_sink_px", 0.0) or 0.0) > 0:
                import weakref
                _m = getattr(pl_module, "metric", None)
                object.__setattr__(self, "_metric_ref", weakref.ref(_m) if _m is not None else None)
                if not bool(getattr(self.config, "sfm_vis_noup", False)):
                    pl_module.on_train_batch_end_hooks.append(self._sfm_noup_clamp)   # 往下沉也靠每步夾住高度上限
            if bool(getattr(self.config, "sfm_vis_noup", False)):
                if not bool(getattr(self.config, "sfm_vis", False)):
                    raise ValueError("sfm_vis_noup 需要 sfm_vis（沒證據的判定來自視線一致性投票）")
                pl_module.on_train_batch_end_hooks.append(self._sfm_noup_clamp)   # 排在雜訊之後 => 雜訊也推不上去
            if bool(getattr(self.config, "merge_vis_under", False)) and int(getattr(self.config, "merge_interval", 0) or 0) <= 0:
                raise ValueError("merge_vis_under 需要 merge_interval > 0（地下票在合併事件時投）")
            if bool(getattr(self.config, "merge_vis_under_ground", False)) and not (
                    float(getattr(self.config, "sfm_vis_behind_max", 0.0) or 0.0) > 0
                    and float(getattr(self.config, "sfm_vis_behind_max_above_nn", -1.0)) >= 0):
                raise ValueError("merge_vis_under_ground 需要 sfm_vis_behind_max > 0＋sfm_vis_behind_max_above_nn >= 0（局部地面格只在 BH 開時建）")
            if float(getattr(self.config, "px_floor", 0.0) or 0.0) > 0:
                pl_module.on_train_batch_end_hooks.append(self._px_floor_clamp)   # optimizer step 之後 => 把 scale_reg 推下去的拉回下限
            if self.config.dar_lambda > 0:
                # runs after optimizer.step() -> Adam moments stay photometric-only
                pl_module.on_train_batch_end_hooks.append(self._dar_cost_decay)
            if self._r2_on():
                c = self.config
                if int(c.round2_densify_until or 0) <= int(c.round2_from):
                    raise ValueError(f"round2_densify_until（{c.round2_densify_until}）要大於 round2_from（{c.round2_from}）")
                if int(c.densify_until_iter) > int(c.round2_from):
                    raise ValueError(f"densify_until_iter（{c.densify_until_iter}）要 <= round2_from（{c.round2_from}）：第一輪的增生要在 S1 前結束")
                if not bool(getattr(c, "round2_free", False)):
                    pl_module.on_train_batch_end_hooks.append(self._r2_plane_hold)   # 排在雜訊之後 => 雜訊的法向分量也投影掉
            if str(getattr(self.config, "sea_layer_file", "") or ""):
                if not str(getattr(self.config, "sea_layer_obj", "") or ""):
                    raise ValueError("sea_layer_file 要搭配 sea_layer_obj（海面物件 npz）")
                pl_module.on_train_batch_end_hooks.append(self._sea_restore)        # 最後一個 => 雜訊、px_floor 之後再夾
            if bool(getattr(self.config, "sea_noparent", False)) and not str(getattr(self.config, "sea_layer_obj", "") or ""):
                raise ValueError("sea_noparent 要搭配 sea_layer_obj")
            if float(getattr(self.config, "sea_floater_h", -1.0) or -1.0) > 0 and not str(getattr(self.config, "sea_layer_obj", "") or ""):
                raise ValueError("sea_floater_h 要搭配 sea_layer_obj（海面物件的平面與海面格）")

    def after_backward(self, outputs: dict, batch, gaussian_model, optimizers, global_step: int, pl_module: LightningModule) -> None:
        self._ip_step = global_step                     # relocate_gs／add_new_gs 的平面錯開要用（漸增係數）
        _crs = float(getattr(self.config, "cap_res_stage", 0.0) or 0.0)
        if _crs > 0:
            if getattr(self, "_stage_n0", None) is None:
                self._stage_n0 = int(gaussian_model.n_gaussians)
            _rs = float(getattr(pl_module, "_res_now", 1.0) or 1.0)
            _fr = min(1.0, (_rs / _crs) ** 2)
            _extra = max(0, int(self.config.cap_max) - self._stage_n0)
            _cut = int(round((1.0 - _fr) * _extra))
            if _cut != getattr(self, "_stage_cut", None):
                print(f"[cap-res-stage] {'✅ 首次觸發 ' if getattr(self, '_stage_cut', None) is None else ''}step {global_step}：訓練解析度 x{_rs:g}"
                      f" => 多出的額度放 {_fr * 100:.0f}%｜起點 {self._stage_n0:,}、cap {int(self.config.cap_max):,}"
                      f" => 現在上限 {int(self.config.cap_max) - _cut:,}（現有 {gaussian_model.n_gaussians:,}）", flush=True)
            self._stage_cut = _cut
        if (float(getattr(self.config, "sh_narrow_kappa", 0.0) or 0.0) > 0 or bool(getattr(self.config, "sh_narrow_track", False))) \
                and global_step % max(1, int(getattr(self.config, "sh_narrow_every", 4) or 1)) == 0:
            self._sh_narrow_step(outputs, batch, gaussian_model, global_step, pl_module)   # optimizer step 之前（梯度已算好）收縮
        if (str(getattr(self.config, "sea_layer_file", "") or "") or bool(getattr(self.config, "sea_noparent", False))
                or float(getattr(self.config, "sea_floater_h", -1.0) or -1.0) > 0) \
                and not getattr(self, "_sea_ready", False):
            self._sea_setup(gaussian_model)
        if self._r2_on():
            self._round2_tick(gaussian_model, global_step)
        if self._sfm_on():
            if not getattr(self, "_sfm_ready", False):  # 第一次（還沒做任何 optimizer step）=> 位置＝初始化
                self._sfm_setup(gaussian_model, pl_module)
            self._sfm_report(gaussian_model, global_step)
            if int(getattr(self.config, "sfm_vis_stream", 0) or 0) > 0 and getattr(self, "_vis", None) is not None:
                self._v5_vote(gaussian_model, batch, global_step)
        if int(getattr(self.config, "inplane_hold", 0) or 0) > 0:
            self._inplane_project(gaussian_model, global_step)
        # Same event gating as the parent, plus optional screen-size recycling (see the
        # config docstring). The max-radii buffer is a plain tensor that self-heals on any
        # topology change (trim/relocate/add all shift N), like the gg controller's grad buffer.
        # ⚠ LATENT NO-OP FIXED 2026-08-29: `cost_aware_densify` reads `_max_radii2D` but was
        # NOT in this guard list, so it was a **silent no-op** unless one of the other four
        # flags happened to be on. `cad_b12` only measured anything because its script also
        # passed `screen_size_prune_px 300` — by luck, not by design. Same shape as
        # `err_guided_densify`, which was dead code and burned 9.7 h on `egd_b12`.
        # ⛔ 2026-09-05 更正：上面那句「cad_b12 only measured anything because its script also
        #    passed screen_size_prune_px 300」**是錯的，方向相反**。傳 `screen_size_prune_px`
        #    會讓該機制在 `add_new_gs` 之前把視窗清成 None ⇒ cost_aware 反而**永遠不會觸發**。
        #    ⇒ `cad_b12` 與 `fpd_b12` 都沒量到東西。順序 bug 已修（見 ~685 與 ~716）。
        if self.config.screen_size_prune_px > 0 or self.config.dar_lambda > 0 \
                or self.config.max_relocate_frac > 0 or self.config.vpc_prune_frac > 0 \
                or self.config.cost_aware_densify != 0:
            self._update_max_radii(outputs, gaussian_model)   # cost signal for DAR / gate / v-p-c
        # 成本預算（§11.60）：B 與 N 動態解耦（B/N 在軌跡上變動 2.2 倍；15k->30k 顆數 +98%
        # 而成本只 +9.4%）⇒ `cap_max` 按顆數計價是錯的貨幣。這裡量的是正確的貨幣。
        # ⚠ 守衛必須含 `cost_budget_ref_csv` 自己（本檔踩過「守衛不含自己 => 靜默 no-op」）
        if self.config.cost_budget > 0 or self.config.cost_budget_report > 0 or self.config.cost_budget_ref_csv:
            # 閘門的平均視窗＝最近一個 densify 間隔（與報告同寬）；不這樣做，第一個事件會平均到 step 0 以來的全部歷史
            if global_step % self.config.densification_interval == 1:
                self._gate_sum, self._gate_cnt = 0.0, 0
            self._update_load(outputs)
            _cbr = self.config.cost_budget_report
            if _cbr > 0 and global_step % _cbr == 0:
                _n = gaussian_model.n_gaussians
                _l = getattr(self, "_load_max", 0.0)
                print(f"[cost-budget] step {global_step}: N={_n:,} "
                      f"Load(區間最壞視角)={_l:,.0f} Load/N={_l / max(_n, 1):.2f} "
                      f"預算={self.config.cost_budget:,.0f}"
                      f"{'（未設，純標定）' if self.config.cost_budget <= 0 else ''}"
                      f" ｜報告區間 平均={getattr(self, '_rep_sum', 0.0) / max(getattr(self, '_rep_cnt', 0), 1):,.0f}"
                      f" 最壞={getattr(self, '_rep_max', 0.0):,.0f}（{getattr(self, '_rep_cnt', 0)} 視角）"
                      # ⛔⛔ 2026-09-22 拆掉「另一單位／比值」這段：它印出來的值**是錯的**
                      #   （實測 b6 step 21,900 印代理平均 40,xxx，而同一個模型離線量到 7.0M，差 170 倍；
                      #   「退回代理」的警告一次都沒出現 => 不是 tiles 拿不到，根因未查明）。
                      #   **錯的數字比沒有數字更糟** —— 而且這個數的用途正是重新標定 cost_budget。
                      #   ⇒ 換算曲線改用**已驗證的離線路徑**：對中途 ckpt 跑
                      #     `tools/cost_budget_calibrate.py`，它會直接印 ①代理／③精確 的比值。
                      #     實測（b6，conic 開啟）：step 499 **0.716** -> 1,499 1.653 -> 14,999 2.240
                      #     -> 21,920 **2.317**（conic 關閉時是 0.280 -> 1.340）=> **不可用常數換算**。
                      )
                # 報告自己的視窗（2026-09-14）：與 add_new_gs 閘門用的 `_load_max` 分開，互不干擾。
                #   ⚠ 原本的「Load(區間最壞視角)」在沒設預算時從不歸零 => 其實是從頭累積的最大值。
                self._rep_sum, self._rep_cnt, self._rep_max = 0.0, 0, 0.0
        self._rep_sum_alt = 0.0
        # ★ 2026-09-05 閘門：`_accumulate_error_score` 是**唯一沒有守衛、每步都跑**的助手
        #   （全幅 avg_pool2d + N x 3 的投影矩陣乘）。它的消費者：
        #     err_unlock_frac / err_guided_densify / transparent_corrector  —— 現行配方全是 0
        #     `_report_densify_blindness`（只印字，不影響訓練）
        #   ⇒ 現行配方下它是純診斷成本。守衛含**所有**消費者（稽核清單 §7 的教訓）。
        if (self.config.err_unlock_frac > 0 or self.config.err_guided_densify > 0
                or self.config.transparent_corrector > 0 or self.config.densify_blind_report):
            self._accumulate_error_score(outputs, batch, gaussian_model)
        # ⚠ 守衛必須含 `ac_densify` 自己（`cost_aware_densify` 曾因守衛不含自己而靜默 no-op）
        # ⚠ 守衛必須含**所有**消費者（ac_shrink 也讀 _ac_score）——
        #   cost_aware_densify 就是因為守衛不含自己而靜默 no-op（稽核清單 §7）
        if self.config.ac_densify > 0 or self.config.ac_shrink > 0:
            self._accumulate_ac_score(outputs, batch, gaussian_model)
        if self.config.absgrad_report > 0 or self.config.absgrad_densify > 0:
            # densify 用途下也要累積 `|g|`（原本只有 report 會觸發累積）
            self._absgrad_report(outputs, gaussian_model, global_step)
        if self.config.vpc_report > 0:
            self._vpc_report(gaussian_model, global_step)

        # Option-4 emergency path: per-step monster recycle, decoupled from the
        # densify-event schedule (closes the temporal gap that OOM'd b12@2M K=2).
        # LATENT BUG FIXED 2026-07-28 (never ran, so no past result is affected): this path is
        # PER-STEP, but `_max_radii2D` is a window that gets cleared at every densify event, so
        # for ~150 steps after each event most points read 0 and the emergency prune would
        # silently under-detect exactly when a monster is most likely to be forming. Every
        # other consumer of the window runs AT densify events (where it holds a full interval),
        # which is why only this path and DAR were affected. Use the analytic projection.
        if self.config.screen_prune_emergency_px > 0:
            from internal.utils.strip_cameras import projected_radius
            self._max_radii2D = projected_radius(gaussian_model.get_xyz.detach(),
                                                 gaussian_model.get_scales().detach(), batch[0])
            hot = self._max_radii2D > self.config.screen_prune_emergency_px
            n_hot = int(hot.sum())
            if n_hot > 0:
                print(f"[screen-prune EMERGENCY] step {global_step}: recycling {n_hot} runaway "
                      f"Gaussians (radius > {self.config.screen_prune_emergency_px}px, "
                      f"max {int(self._max_radii2D.max())}px)")
                with torch.no_grad():
                    if self._growing(global_step):
                        self.relocate_gs(gaussian_model, optimizers, hot)  # recycle into supply
                    else:
                        self._prune_points(hot, gaussian_model, optimizers)  # harvest: just remove
                self._max_radii2D = None
                self._max_tiles2D = None

        if self.config.freeze_opacity_after_densify and global_step >= self.config.densify_until_iter:
            gaussian_model.gaussians["opacities"].grad = None

        if not self._growing(global_step):              # ★ 11-12 兩輪流程：第二輪的增生期也算（關的時候＝global_step >= densify_until_iter）
            _mi = int(getattr(self.config, "merge_interval", 0) or 0)
            if _mi > 0 and global_step % _mi == 0 and self._merge_window(global_step):
                if bool(getattr(self.config, "merge_prune", False)):
                    with torch.no_grad():
                        self._merge_event(gaussian_model, optimizers, global_step, prune=True)
                elif not getattr(self, "_merge_harvest_warned", False):
                    self._merge_harvest_warned = True
                    print(f"⚠⚠ [merge] step {global_step}：增生期已結束，relocate 模式（merge_prune false）沒有 relocation 可交 => 不合併；"
                          "要在後半合併請開 merge_prune", flush=True)
            # ★ 收割期回收（使用者 2026-09-01 提案）：densify 停了，但 opacity 兩極化持續
            # 製造死粒子（判死 3.77% -> 15.03%，§11.62），而回收路徑在這裡 early-return
            # ⇒ 那些粒子躺到結束，什麼也不做。本旗標讓 relocation 繼續，**但不成長**
            # （只呼叫 relocate，不呼叫 add_new_gs ⇒ N 不變 ⇒ 不動 cap/VRAM）。
            #
            # 為什麼值得試（與已知淨負的 churn 的差別）：
            #   ⚠ notrim2 的 27,700 步純 churn 實測淨負（§11.26），**是同一個操作**。
            #   但那時 `probs = opacity`（盲目）；現在 `probs = o*(1+w|g|/mean|g|)`
            #   ⇒ 送去的地方變成「梯度說缺細節的地方」，而那是唯一驗證過有效的機制。
            #   強度也小：死亡累積 0.375pp/1000 步 x 間隔 150 = 每次約 0.056% 的族群。
            # ⚠ 成本在**目的地**：relocate 會 reset 宿主的 Adam 動量（MCMC 論文 §3.4），
            #   而收割期的宿主正是在收斂外觀的那些 ⇒ 這就是 churn 淨負的機制。
            # ⚠ 門檻用 `min_opacity` 即可：實測 `o<0.005` 與 `o<=1/255` 選到同一批
            #   （15.03% vs 14.96%，比 0.995，§11.61）⇒ 再收緊門檻沒有意義。
            if bool(getattr(self.config, "harvest_prune_dead", False)) and not self.config.harvest_relocate:
                self._harvest_prune_dead(gaussian_model, optimizers, global_step)
            if self.config.harvest_relocate and global_step % self.config.densification_interval == 0:
                with torch.no_grad():
                    _dead = (gaussian_model.get_opacities()
                             <= self._current_min_opacity(global_step)).squeeze(-1)
                    _n_dead = int(_dead.sum())
                    if _n_dead > 0:
                        self.relocate_gs(gaussian_model, optimizers, _dead)
                        if global_step % 3000 == 0:
                            print(f"[harvest-relocate] step {global_step}: 回收 {_n_dead} 顆"
                                  f"（{_n_dead / max(gaussian_model.n_gaussians, 1):.3%} 的族群）")
            if self.config.harvest_dust_trim_interval > 0 \
                    and global_step % self.config.harvest_dust_trim_interval == 0:
                with torch.no_grad():
                    o = gaussian_model.get_opacities().squeeze(-1)
                    sc = gaussian_model.get_scales()
                    dust = (o < self.config.harvest_dust_opacity) \
                        & (sc.max(dim=-1).values < self.config.harvest_dust_px)
                    n_dust = int(dust.sum())
                    if n_dust > 0:
                        self._prune_points(dust, gaussian_model, optimizers)
                        print(f"[harvest-dust] step {global_step}: pruned {n_dust} dust points -> N={gaussian_model.n_gaussians}")
            return
        if global_step <= self.config.densify_from_iter:
            return
        if global_step % self.config.densification_interval != 0:
            return

        with torch.no_grad():
            # ★ 路徑 a：Elongation Filter 硬剪（CityGaussian V2 的做法）。
            #   必須在建 dead_mask **之前**做 —— `_prune_points` 會改變 N，
            #   而後面所有 mask 都是按當下的 N 建的（這是本檔踩過的形狀：
            #   `_max_radii2D` 與 dead_mask 長度不一致就靜默跳過）。
            if self.config.elongation_prune > 0:
                _sc = gaussian_model.get_scales()
                _el = _sc.max(dim=-1).values / _sc.min(dim=-1).values.clamp_min(1e-12)
                _em = _el > self.config.elongation_prune
                _n = int(_em.sum())
                if not getattr(self, "_elong_reported", False):
                    self._elong_reported = True
                    print(f"[elongation-prune] ✅ 首次觸發 step {global_step}："
                          f"門檻 {self.config.elongation_prune}，命中 {_n:,} 顆 "
                          f"({100*_n/max(_el.numel(),1):.2f}%)，長寬比中位 "
                          f"{float(_el.median()):.2f}／p99 {float(_el.quantile(0.99)):.1f}", flush=True)
                if _n > 0:
                    self._prune_points(_em, gaussian_model, optimizers)
                    if global_step % 3000 == 0:
                        print(f"[elongation-prune] step {global_step}: -{_n:,} => "
                              f"N={gaussian_model.n_gaussians:,}", flush=True)
                if self._max_radii2D is not None:
                    self._max_radii2D = None
                    self._max_tiles2D = None      # N 變了，舊視窗長度對不上
            _merge_dead = None
            _mi = int(getattr(self.config, "merge_interval", 0) or 0)
            if _mi > 0 and self._merge_window(global_step) and global_step % _mi == 0:
                _merge_dead = self._merge_event(gaussian_model, optimizers, global_step, prune=bool(getattr(self.config, "merge_prune", False)))
            death_line = self._current_min_opacity(global_step)
            dead_mask = (gaussian_model.get_opacities() <= death_line).squeeze(-1)
            _kp = float(getattr(self.config, "relocate_protect_absgrad", 0.0) or 0.0)
            if _kp > 0:
                _g = getattr(self, "_absgrad_accum", None)
                if _g is not None and _g.shape[0] == dead_mask.shape[0] and float(_g.sum()) > 0:
                    _prot = dead_mask & (_g > _kp * _g.mean())
                    dead_mask = dead_mask & ~_prot
                    if not getattr(self, "_reloc_prot_announced", False) or global_step % 3000 == 0:
                        self._reloc_prot_announced = True
                        print(f"[relocate-protect] {'✅' if global_step < 3000 else '　'} step {global_step}：死亡 {int(dead_mask.sum()) + int(_prot.sum()):,} 顆中 "
                              f"{int(_prot.sum()):,} 顆 |g| > {_kp:g}x 平均 => 這次不回收", flush=True)
                elif not getattr(self, "_reloc_prot_warned", False):
                    self._reloc_prot_warned = True
                    print("⚠⚠ [relocate-protect] 拿不到 |g|（absgrad_densify 沒開或長度不符）=> 這次不保護", flush=True)
            if self.config.min_opacity_final > 0 and global_step % 1500 == 0:
                print(f"[death-line] step {global_step}: min_opacity {death_line:.4f}, dead {int(dead_mask.sum())}")
            # value-per-cost channel: render-grounded value (multi-view alpha-blending
            # contribution) over render-grounded cost (screen tile footprint). Catches
            # what the opacity death-line cannot: the near-camera monster has o=0.028
            # (not low enough to die) but a frame-filling footprint -> v/c collapses.
            # ORDER MATTERS: this must run BEFORE screen_size_prune clears _max_radii2D,
            # since both read the same radii window (see the 2026-07-27 review — the old
            # code snapshotted the window instead, and the snapshot went stale on every
            # add_new_gs, so v/c silently never fired).
            vpc_mask = self._value_per_cost_mask(gaussian_model, global_step)
            if vpc_mask is not None:
                n_vpc = int((vpc_mask & ~dead_mask).sum())
                dead_mask = dead_mask | vpc_mask
                if n_vpc > 0:
                    print(f"[value-per-cost] step {global_step}: +{n_vpc} recycled (v/c bottom {self.config.vpc_prune_frac:.1%})")
            # ★ 路徑 b：長寬比併入死亡判準 => 由 MCMC relocate（搬移）而非刪除。
            #   ⚠ 與 `vpc_prune_frac`（-2.34 dB）是同一個機制，先驗不利，見 config docstring。
            if self.config.elongation_relocate > 0:
                _sc = gaussian_model.get_scales()
                _el = _sc.max(dim=-1).values / _sc.min(dim=-1).values.clamp_min(1e-12)
                _em = _el > self.config.elongation_relocate
                _n_new = int((_em & ~dead_mask).sum())
                if _n_new > 0:
                    dead_mask = dead_mask | _em
                if not getattr(self, "_elong_reported", False):
                    self._elong_reported = True
                    print(f"[elongation-relocate] ✅ 首次觸發 step {global_step}："
                          f"門檻 {self.config.elongation_relocate}，命中 {int(_em.sum()):,} 顆"
                          f"（新增 {_n_new:,}，長寬比中位 {float(_el.median()):.2f}"
                          f"／p99 {float(_el.quantile(0.99)):.1f}）", flush=True)
                elif global_step % 3000 == 0:
                    print(f"[elongation-relocate] step {global_step}: +{_n_new:,} 搬移", flush=True)
            if self.config.screen_size_prune_px > 0 and self._max_radii2D is not None \
                    and self._max_radii2D.shape[0] == dead_mask.shape[0]:
                big_mask = self._max_radii2D > self.config.screen_size_prune_px
                n_big = int(big_mask.sum())
                if n_big > 0:
                    dead_mask = dead_mask | big_mask
                    print(f"[screen-size prune] step {global_step}: recycling {n_big} Gaussians with radius > {self.config.screen_size_prune_px}px (max {int(self._max_radii2D.max())}px)")
                # ⚠⚠ 2026-09-05 BUG 修正（第 7 個靜默 no-op，代價 = fpd_b12 的 9.6h）：
                # 這裡原本就把視窗清成 None，但 `add_new_gs`（下面第 ~716 行）才是
                # `cost_aware_densify` 讀 `_max_radii2D` 的地方 ⇒ 只要 `screen_size_prune_px > 0`
                # （現行最佳配方就有，300），cost_aware **永遠讀到 None、整段跳過**。
                # ⇒ `fpd_b12`（cost_aware -0.5）與更早的 `cad_b12` **都沒有量到任何東西**。
                # ⛔ 連帶推翻本檔 ~521 行的註解「cad_b12 only measured anything because its
                #    script also passed screen_size_prune_px 300」—— 方向相反，那正是讓它失效的原因。
                # 清除改到 `add_new_gs` 之後（見該處）。此時 N 尚未變（relocate 就地搬、
                # add_new_gs 先算 probs 再 append），所以 shape 檢查仍成立。
            # Observability: relocate_gs has no cap, and uncapped condemnation costs a churn
            # tax (gsplat-probe experience). Report the BREAKDOWN, not just the total —
            # measured 2026-07-27 that a 44% total is ~38% stock opacity deaths (normal in
            # early densify, A' had the same) + 5% v/c + <1% radius, so a bare total would
            # cry wolf. Only the non-stock channels are ours to tune.
            # Relocation gate: bound the churn volume, spending the budget on the most
            # expensive dead points first (see max_relocate_frac docstring).
            if self.config.max_relocate_frac > 0:
                n_pts = dead_mask.shape[0]
                budget = int(n_pts * self.config.max_relocate_frac)
                n_dead = int(dead_mask.sum())
                if n_dead > budget > 0:
                    dead_idx = dead_mask.nonzero(as_tuple=True)[0]
                    if self._max_radii2D is not None and self._max_radii2D.shape[0] == n_pts:
                        priority = self._max_radii2D[dead_idx].float()       # cost-first
                    else:
                        priority = -gaussian_model.get_opacities().squeeze(-1)[dead_idx]
                    keep = dead_idx[torch.topk(priority, budget).indices]
                    dead_mask = torch.zeros_like(dead_mask)
                    dead_mask[keep] = True
                    if global_step % 1500 == 0:
                        print(f"[reloc-gate] step {global_step}: {n_dead} dead -> relocating {budget} "
                              f"({self.config.max_relocate_frac:.0%} cap, most-expensive first)")
            if global_step % 1500 == 0:
                op_frac = float((gaussian_model.get_opacities().squeeze(-1) <= death_line).float().mean())
                print(f"[dead-mask] step {global_step}: total {float(dead_mask.float().mean()):.1%} "
                      f"= opacity {op_frac:.1%} (stock, pre-gate) + our channels")
            if self.config.densify_blind_report:
                self._report_densify_blindness(gaussian_model, global_step)
            self._err_triggered_unlock(gaussian_model, optimizers, global_step)
            # ★ 2026-10-24：參數非有限的顆粒（compute_relocation 修正前在 o=1.0 算出的 NaN scale）併入死亡 => 搬家，
            #   再清它們的 Adam 狀態（relocate_gs 依論文只清宿主、保留被搬者的動量，而 NaN 動量會讓它下一步又變 NaN）
            _nf = ~(torch.isfinite(gaussian_model.scales).all(-1) & torch.isfinite(gaussian_model.means).all(-1)
                    & torch.isfinite(gaussian_model.opacities).all(-1))
            _nf_idx = None
            if bool(_nf.any()):
                _nf_idx = _nf.nonzero(as_tuple=True)[0]
                dead_mask = dead_mask | _nf
                print(f"[nonfinite] ⚠⚠ step {global_step}: {_nf_idx.numel():,} 顆參數非有限 => 併入死亡搬家、清 Adam 狀態", flush=True)
            if _merge_dead is not None:
                dead_mask = dead_mask | _merge_dead             # 合併掉的 j：不受 relocate_protect 保護、一定搬走
            _sf = self._sea_floater_mask(gaussian_model, global_step)
            if _sf is not None:
                dead_mask = dead_mask | _sf                       # ★ 11-17 規格 6 v2 B：海面上方的孤立浮塊搬走
            if int(getattr(self.config, "occl_recycle_min", 0) or 0) > 0 and global_step >= int(getattr(self.config, "occl_from_iter", 3000)):
                dead_mask = self._occl_step(gaussian_model, outputs, batch, dead_mask, global_step)
            dead_mask = self._anchor_exclude(dead_mask, gaussian_model)        # 錨點不給補洞拿去用（relocate_gs 也會再擋一次）
            # ★ 11-12 兩輪流程：補洞只在第一輪的增生期（第二輪的新顆粒只能從表面顆粒生；renderer 也只在 < densify_until 的補洞步強制完整路徑）
            if float(getattr(self.config, "hole_fill_frac", 0.0) or 0.0) > 0 and global_step >= int(getattr(self.config, "hole_fill_from_iter", 1000)) \
                    and global_step < int(self.config.densify_until_iter):
                dead_mask = self._hole_fill(gaussian_model, optimizers, outputs, batch, pl_module, dead_mask, global_step)
            self.relocate_gs(gaussian_model, optimizers, dead_mask)
            if _nf_idx is not None:
                self.replace_tensors_to_optimizers(gaussian_model, optimizers, inds=_nf_idx)
            # ★ 2026-09-05：被 relocate 的粒子已經換位置換尺度了，但 `_max_radii2D` 還是
            #   **搬走前**的半徑。`add_new_gs`（下一行）的 `cost_aware_densify` 會讀它
            #   ⇒ 會用陳舊的大半徑去加權「剛剛被搬走、現在很小」的粒子。歸零才正確。
            #   （這是原本「screen_size_prune 與 cost_aware 不能同時開」的真正原因；
            #     修掉之後兩者可以並存 —— 而 v2 的 OOM 證明 prune 是承重的、不能拿掉。）
            if self._max_radii2D is not None and self._max_radii2D.shape[0] == dead_mask.shape[0]:
                self._max_radii2D[dead_mask] = 0
            # ⚠⚠ 2026-09-21：這兩行原本被我插成 8 格縮排（patch 用寫死縮排的字串 .replace，
            #   而 8 格版本是 16 格版本的子字串 => 配上了但只帶 8 格）=> 整段 densify 尾巴
            #   （含 add_new_gs）掉進這個 if 的 body，而 `_max_tiles2D` 在 exact_tile_cost=False
            #   時恆為 None => **add_new_gs 一次都沒被呼叫**，N 只被 trim 剪、每 500 步 -10%。
            #   Python 照樣通過語法檢查。燒掉 lab 四個跑次。
            if self._max_tiles2D is not None and self._max_tiles2D.shape[0] == dead_mask.shape[0]:
                self._max_tiles2D[dead_mask] = 0
            _n_before_add = gaussian_model.n_gaussians
            self._cur_step = global_step          # 相對預算的 rho(t) 與 Load_ref(t) 需要目前步數
            self.add_new_gs(gaussian_model, optimizers)
            if getattr(self.config, "churn_report", False):
                _n_after_add = gaussian_model.n_gaussians
                if not getattr(self, "_churn_announced", False):
                    self._churn_announced = True
                    print("[churn] ✅ 首次觸發：每個 densify 事件印一行（純打印，不改行為）", flush=True)
                print(f"[churn] step {global_step}: N={_n_before_add:,} dead->relocate={int(dead_mask.sum()):,} "
                      f"新增={_n_after_add - _n_before_add:,} => N={_n_after_add:,}", flush=True)
            # ★ 視窗在**所有**消費者用完之後才清（2026-09-05 修）。
            #   消費者順序：vpc -> screen_size_prune -> add_new_gs(cost_aware)。
            #   `add_new_gs` 會 append ⇒ 之後 shape 就對不上，所以必須在這裡清。
            self._max_radii2D = None
            self._max_tiles2D = None
            if self._tc_last is not None:
                print(f"[transparent-corrector] step {global_step}: {self._tc_last[0]}/{self._tc_last[1]} "
                      f"個高誤差高不透明父代的子代改為 opacity {self.config.transparent_corrector}")
                self._tc_last = None
            self._err_score = None                 # window restarts with the next interval
            _mi = int(getattr(self.config, "morton_reorder_interval", 0) or 0)
            if _mi > 0 and (global_step % _mi == 0
                            or global_step + self.config.densification_interval >= self._grow_end(global_step)):
                self._morton_reorder(gaussian_model, optimizers, global_step, pl_module, batch)

    _PER_PARTICLE = {"_birth": -1, "_occ_n": 0, "_see_n": 0, "_anchor": -1, "_sea": -1, "_noup_z": float("inf"), "_shn_s": 0.0, "_shn_k": 0.0,
                     "_pxf_log": float("-inf"), "_sfm_under": 0,
                     "_r2_surf": False, "_r2_born": True, "_r2_p0": 0.0, "_r2_n0": 0.0,
                     "_v5_free": 0.0, "_v5_cov": 0.0}
    # 跟著 N 走的逐顆狀態 => 新增時補的值（_pxf_log：px_floor 的 log 下限，-inf＝不夾；_sfm_under：v4 地下票，0＝沒判／等下次投票）

    def _per_particle_extend(self, n0: int, n1: int) -> None:
        for k, fill in self._PER_PARTICLE.items():
            t = getattr(self, k, None)
            if t is not None:
                setattr(self, k, torch.cat([t, torch.full((n1 - n0,) + tuple(t.shape[1:]), fill, dtype=t.dtype, device=t.device)])
                        if t.shape[0] == n0 else None)

    # ────────── 增生方向限制（inplane_*）
    def _sfmn_setup(self, pl_module) -> None:
        """讀可靠 SfM（只取初始化顆粒範圍外擴 10% 內的）建 k 近鄰平面；sfm_normal_init 時當場轉 init 顆粒。"""
        import os
        import numpy as np
        from .sfm_normals import SfMNormals, snap_rotations
        root = pl_module.trainer.datamodule.hparams["path"]
        cands = [os.path.join(root, "sparse", "0", "points3D.bin"), os.path.join(root, "sparse", "points3D.bin")]
        f = next((x for x in cands if os.path.isfile(x)), None)
        if f is None:
            print(f"⚠⚠ [sfm-normal] 找不到 points3D.bin（{cands}）=> sfm_normal_* 不會生效", flush=True)
            return
        gm = pl_module.gaussian_model
        X0 = gm.gaussians["means"].detach().float().cpu().numpy()
        lo, hi = X0.min(0), X0.max(0)
        pad = 0.1 * (hi - lo)
        P = self._reliable_sfm(f)
        P = P[np.all((P >= lo - pad) & (P <= hi + pad), axis=1)]
        k = int(getattr(self.config, "sfm_normal_k", 16) or 16)
        self._sfmn = SfMNormals(P, k=k)
        print(f"[sfm-normal] SfM {len(P):,} 點、k {k}、鄰域平坦 {100 * float(self._sfmn.flat.mean()):.0f}%", flush=True)
        if bool(getattr(self.config, "sfm_normal_init", False)):
            st = snap_rotations(gm, self._sfmn)
            msg = (f"init {st['n']:,} 顆裡有效 {st['ok']:,}（{100 * st['ok'] / max(st['n'], 1):.1f}%；其中立面 {st['facade']:,}）、平均轉 {st['deg']:.0f}°")
            print(f"[sfm-normal] {'✅' if st['ok'] > 0 else '⚠⚠ 拿不到有效法向'} {msg}", flush=True)

    def _sfmn_snap(self, gaussian_model, idx: torch.Tensor, what: str, step: int) -> None:
        sn = getattr(self, "_sfmn", None)
        if sn is None or not bool(getattr(self.config, "sfm_normal_snap", False)) or idx.numel() == 0:
            return
        from .sfm_normals import snap_rotations
        st = snap_rotations(gaussian_model, sn, idx)
        acc = getattr(self, "_sfmn_acc", None) or {}
        a = acc.setdefault(what, [0, 0])
        a[0] += st["n"]; a[1] += st["ok"]
        self._sfmn_acc = acc
        if not getattr(self, f"_sfmn_ann_{what}", False):
            setattr(self, f"_sfmn_ann_{what}", True)
            print(f"[sfm-normal] ✅ 首次套到{what} step {step}：{st['n']:,} 顆裡有效 {st['ok']:,}、平均轉 {st['deg']:.0f}°", flush=True)
        elif step % 3000 < int(self.config.densification_interval):
            print(f"[sfm-normal] step {step}：累計{'、'.join(f'{k} {v[1]:,}／{v[0]:,}' for k, v in acc.items())} 顆被轉到 SfM 平面", flush=True)

    def _inplane_ramp(self, step: int) -> float:
        c = self.config
        return ramp(int(step), int(getattr(c, "inplane_ramp_from", 1000)), int(getattr(c, "inplane_ramp_until", 10000)))

    def _inplane_on(self) -> bool:
        return float(getattr(self.config, "inplane_offset", 0.0) or 0.0) > 0 or int(getattr(self.config, "inplane_hold", 0) or 0) > 0

    def _inplane_birth(self, gaussian_model, idx: torch.Tensor) -> None:
        """idx＝剛出生的新點（已是母點的複本：同位置、同朝向）：記出生步數；inplane_offset>0 時在自己的平面內錯開。"""
        if idx.numel() == 0:
            return
        n = gaussian_model.n_gaussians
        step = int(getattr(self, "_ip_step", 0))
        self._sfmn_snap(gaussian_model, idx, "新點", step)                   # 先轉到 SfM 平面，下面的平面內錯開就沿新平面
        b = getattr(self, "_birth", None)
        if b is None or b.shape[0] != n:
            if b is not None and not getattr(self, "_birth_reset_warned", False):
                self._birth_reset_warned = True
                print(f"⚠⚠ [inplane] 出生紀錄長度 {b.shape[0]:,} ≠ N {n:,} => 重設（之前出生的新點不再受限）", flush=True)
            b = torch.full((n,), -1, dtype=torch.long, device=idx.device)
        b[idx] = step
        self._birth = b
        r = self._inplane_ramp(step)
        off = float(getattr(self.config, "inplane_offset", 0.0) or 0.0) * r
        if off > 0:
            from .merge_ops import _qmat
            g = gaussian_model.gaussians
            R = _qmat(g["rotations"][idx].float())
            smax = torch.exp(g["scales"][idx].float()).max(dim=-1).values
            th = torch.rand(idx.numel(), device=idx.device) * (2 * math.pi)
            d = torch.cos(th)[:, None] * R[:, :, 0] + torch.sin(th)[:, None] * R[:, :, 1]
            g["means"][idx] = (g["means"][idx].float() + off * smax[:, None] * d).to(g["means"].dtype)
        if not getattr(self, "_inplane_announced", False) and r > 0 and self._inplane_on():
            self._inplane_announced = True
            print(f"[inplane] ✅ 首次觸發 step {step}：本次出生 {idx.numel():,} 顆；平面內錯開 {off:.2f}×長軸、"
                  f"梯度限制 {int(getattr(self.config, 'inplane_hold', 0) or 0)} 步（漸增 {100 * r:.0f}%）", flush=True)

    def _inplane_project(self, gaussian_model, step: int) -> None:
        """出生 inplane_hold 步內的新點：位置梯度去掉 漸增係數 × 法向分量。"""
        b = getattr(self, "_birth", None)
        g = gaussian_model.gaussians["means"].grad
        if b is None or g is None or b.shape[0] != g.shape[0]:
            return
        r = self._inplane_ramp(step)
        if r <= 0:
            return
        sel = torch.nonzero((b >= 0) & (step - b < int(self.config.inplane_hold)), as_tuple=True)[0]
        if sel.numel() == 0:
            return
        from internal.metrics.geom_gate import quat_normals
        with torch.no_grad():
            n = quat_normals(gaussian_model.gaussians["rotations"][sel].float())
            gs = g[sel].float()
            g[sel] = (gs - r * (gs * n).sum(-1, keepdim=True) * n).to(g.dtype)
        if step % 2000 == 0:
            print(f"[inplane] step {step}：限制中的新點 {sel.numel():,}／{b.shape[0]:,}（漸增 {100 * r:.0f}%）", flush=True)

    # ────────── SfM 錨點與 SfM 增生限制（sfm_*；2026-11-05）
    # ────────── 定價自決容量（price_*）
    def _price_on(self) -> bool:
        return float(getattr(self.config, "price_lambda", 0.0) or 0.0) > 0

    @torch.no_grad()
    def price_update(self, step: int, gaussian_model, V: torch.Tensor, C: torch.Tensor, seen: torch.Tensor, low: torch.Tensor) -> None:
        """renderer 的累加式 trim 在剪枝「之前」呼叫（V、C、seen、low 都是這輪 trim 的、長度＝目前 N）。
        依這段期間的 V/C 重訂這塊的容量 cap_t；設了 price_stop_tol 時，容量收斂就提早結束增生。"""
        c = self.config
        if not self._price_on() or step < int(getattr(c, "price_from_iter", 3000)):
            return
        lam = float(c.price_lambda)
        n = V.shape[0]
        b = getattr(self, "_birth", None)
        age_ok = (step - b >= int(getattr(c, "price_probation", 500))) if (b is not None and b.shape[0] == n) else torch.ones_like(seen)
        known = seen & age_ok & ~low
        ok = known & (V / torch.clamp_min(C, 1.0) >= lam)
        unknown = ~known & ~low
        n_ok = int(ok.sum()) + int(unknown.sum())
        cap_hw = int(c.cap_max)
        cap_t = int(min(max(n_ok / float(getattr(c, "price_headroom", 0.9)), int(getattr(c, "price_cap_min", 200000))), cap_hw))
        prev = getattr(self, "_price_cap", None)
        self._price_cap = cap_t
        self._cap_cut = cap_hw - cap_t        # add_new_gs 的上限＝cap_max − _cap_cut＝cap_t（訓練中合併之後再往下扣，下一輪重算）
        nk = int(known.sum())
        msg = (f"[price] step {step}：N {n:,}（這輪剪 {int(low.sum()):,}）；已知 {nk:,} 中 V/C >= {lam:.2e} 的 {int(ok.sum()):,}"
               f"（{int(ok.sum()) / max(nk, 1):.1%}）、未知 {int(unknown.sum()):,} => cap {prev if prev is not None else cap_hw:,} -> {cap_t:,}")
        if not getattr(self, "_price_announced", False):
            self._price_announced = True
            print(f"[price] ✅ 首次觸發：每塊容量改由價格決定（λ {lam:.2e}、試用期 {int(getattr(c, 'price_probation', 500))} 步、"
                  f"headroom {float(getattr(c, 'price_headroom', 0.9)):.2f}、硬體上限 {cap_hw:,}）", flush=True)
        print(msg, flush=True)
        tol = float(getattr(c, "price_stop_tol", 0.0) or 0.0)
        if tol > 0 and step < int(c.densify_until_iter):
            h = self.__dict__.setdefault("_price_hist", [])
            h.append(cap_t)
            k = int(getattr(c, "price_stop_patience", 3))
            if step >= int(getattr(c, "price_stop_from", 6000)) and len(h) > k:
                rel = [abs(h[-i] - h[-i - 1]) / max(h[-i - 1], 1) for i in range(1, k + 1)]
                if max(rel) < tol:
                    old = int(c.densify_until_iter)
                    c.densify_until_iter = int(step)   # renderer 的 trim／累加、absgrad、補洞事件都讀這個 => 一起結束
                    print(f"[price-stop] ✅ step {step}：最近 {k} 次 cap 變動 {', '.join(f'{x:.1%}' for x in rel)} 都 < {tol:.0%}"
                          f" => 增生提早結束（densify_until {old:,} -> {step:,}；cap {cap_t:,}）", flush=True)

    def _sfm_on(self) -> bool:
        c = self.config
        return self._anchors_wanted() or float(getattr(c, "sfm_birth_radius", 0.0) or 0.0) > 0 or bool(getattr(c, "sfm_vis", False)) \
            or bool(getattr(c, "merge_vis_under", False)) or bool(getattr(c, "sfm_vis_gate", False))

    def _anchors_wanted(self) -> bool:
        return bool(getattr(self.config, "sfm_lock", False)) or bool(getattr(self.config, "sfm_track", False))

    def _anchor_fate(self, idx_mask, why: str) -> None:
        """追蹤模式：這些錨點被挪走或刪掉 => 記帳（挪走的同時解除錨點身分）。鎖定模式下錨點不會走到這裡。"""
        a = getattr(self, "_anchor", None)
        if a is None or a.shape[0] != idx_mask.shape[0]:
            return
        hit = idx_mask & (a >= 0)
        n = int(hit.sum())
        if n:
            f = getattr(self, "_anchor_fates", None) or {}
            f[why] = f.get(why, 0) + n
            self._anchor_fates = f
            if why in ("搬家", "補洞"):
                a[hit] = -1

    @staticmethod
    def _reliable_sfm(path: str):
        """可靠 SfM 點（track>=3、重投影誤差<1.5 px；同 geom_gate／研究總覽的定義）=> [M,3] float64。"""
        import numpy as np
        from internal.utils import colmap_fast
        if colmap_fast.enabled():                                    # ★ 11-14 demo 模式：陣列化＋快取（同樣的點、同樣的順序）
            d = colmap_fast.points3D_arrays(path)
            keep = (np.diff(d["off"]) >= 3) & (d["err"] < 1.5)
            return np.ascontiguousarray(d["xyz"][keep], dtype=np.float64).reshape(-1, 3)
        from internal.utils.colmap import read_points3D_binary
        pts = read_points3D_binary(path)
        return np.array([p.xyz for p in pts.values() if len(p.image_ids) >= 3 and p.error < 1.5], dtype=np.float64).reshape(-1, 3)

    def _sfm_build(self, sfm, X0: torch.Tensor) -> None:
        """距離場（只蓋初始化顆粒的範圍＋邊界）與錨點。sfm＝可靠 SfM 點 [M,3]；X0＝開訓時的顆粒位置。"""
        import numpy as np
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
        c = self.config
        dev = X0.device
        X = X0.detach().float().cpu().numpy()
        r = float(getattr(c, "sfm_birth_radius", 0.0) or 0.0)
        pad = max(0.1, 2 * r)
        # 範圍：x／y 取 0.5～99.5% 分位、z 取 1～99.5%（b3 的 init 有離群點把 z 拉到 −1.5 km => 0.1% 分位會讓體素放大到 2.4 m）；
        # 範圍外的顆粒距離＝inf（算「離 SfM 很遠」）
        lo = np.quantile(X, [0.005, 0.005, 0.01], axis=0).diagonal() - pad
        hi = np.quantile(X, 0.995, axis=0) + pad
        v = float(getattr(c, "sfm_dist_voxel", 0.01) or 0.01)
        while np.prod(np.ceil((hi - lo) / v)) > 1.5e8:
            v *= 1.25
        shp = np.ceil((hi - lo) / v).astype(int)
        S = sfm[np.all((sfm >= lo) & (sfm < hi), axis=1)]
        occ = np.zeros(shp, dtype=bool)
        if len(S):
            ci = np.floor((S - lo) / v).astype(int)
            occ[ci[:, 0], ci[:, 1], ci[:, 2]] = True
        d = distance_transform_edt(~occ) * v if occ.any() else np.full(shp, np.inf)
        q = v / 2                                                            # 存成 uint8、單位半個體素（上限 127.5 個體素）
        self._sfm_grid = torch.from_numpy(np.minimum(np.round(d / q), 255).astype(np.uint8)).to(dev)
        self._sfm_lo = torch.tensor(lo, dtype=torch.float32, device=dev)
        self._sfm_vox, self._sfm_q = v, q
        del d, occ
        msg = f"距離場 {tuple(int(s) for s in shp)}（體素 {v * 100:.1f} m）、塊範圍內可靠 SfM {len(S):,}"
        if self._anchors_wanted():
            dist, _ = cKDTree(sfm).query(X, k=1, distance_upper_bound=1e-5)
            hit = np.isfinite(dist)
            a = torch.full((X.shape[0],), -1, dtype=torch.long, device=dev)
            idx = torch.from_numpy(np.nonzero(hit)[0]).to(dev)
            a[idx] = torch.arange(idx.numel(), device=dev)
            self._anchor = a
            self._anchor_xyz = X0.detach()[idx].clone()
            mode = "鎖定" if bool(getattr(c, "sfm_lock", False)) else "只追蹤"
            msg += f"；錨點（{mode}）{idx.numel():,}／{X.shape[0]:,} 顆（初始化裡與可靠 SfM 重合的）"
            if idx.numel() == 0:
                print("⚠⚠ [sfm] sfm_lock／sfm_track 開著但沒有任何初始化顆粒與可靠 SfM 點重合 => 錨點不會生效（init 不是 SfM 點？）", flush=True)
        print(f"[sfm] ✅ 首次觸發：{msg}", flush=True)

    def _sfm_setup(self, gaussian_model, pl_module) -> None:
        self._sfm_ready = True
        import os
        root = pl_module.trainer.datamodule.hparams["path"]
        cands = [os.path.join(root, "sparse", "0", "points3D.bin"), os.path.join(root, "sparse", "points3D.bin")]
        f = next((x for x in cands if os.path.isfile(x)), None)
        if f is None:
            print(f"⚠⚠ [sfm] 找不到 points3D.bin（{cands}）=> sfm_* 不會生效", flush=True)
            return
        _rel = self._reliable_sfm(f)
        self._sfm_rel = _rel                                       # ★ 11-14 往下沉的細物保護要用（下方 SfM 表面）
        self._sfm_build(_rel, gaussian_model.gaussians["means"])
        if bool(getattr(self.config, "sfm_vis", False)) or bool(getattr(self.config, "merge_vis_under", False)) \
                or bool(getattr(self.config, "sfm_vis_gate", False)):
            self._sfm_vis_build(os.path.dirname(f), pl_module, gaussian_model.gaussians["means"].device)

    def _sfm_vis_build(self, sparse_dir: str, pl_module, dev) -> None:
        """每台本塊訓練相機：它觀測到的可靠 SfM 點（track>=3、誤差<1.5）投影，存每 cell 格的最近／最遠深度（float16，沒點＝nan）。
        相機用 COLMAP 原始 images.bin／cameras.bin（原解析度、x_cam = R x + t），與 dataparser 的降採樣無關（容差是像素比例）。"""
        import os
        import numpy as np
        from internal.utils.colmap import read_points3D_binary, read_images_binary, read_cameras_binary, qvec2rotmat
        c = self.config
        g = int(getattr(c, "sfm_vis_cell", 8) or 8)
        names = None
        try:
            names = set(pl_module.trainer.datamodule.dataparser_outputs.train_set.image_names)
        except Exception:
            pass
        # ★ 11-15 快取（使用者「快取作」）：建格要讀 images.bin／points3D.bin 再把幾百萬個觀測逐台投影（lab 約 40 s／塊）。
        #   鍵＝三個 SfM 檔的大小與修改時間＋格子邊長＋可靠門檻＋本塊相機清單；內容與現場建的逐位元相同（存的就是轉成 float16 之後的格）。
        #   落後上限的局部地面格要用全部可靠 SfM 點 => 那種設定不走快取。CITYGS_SFM_VIS_CACHE=0 關掉。
        _need_gnd = float(getattr(c, "sfm_vis_behind_max", 0.0) or 0.0) > 0 and (float(getattr(c, "sfm_vis_behind_max_above", -1.0)) >= 0
                                                                                 or float(getattr(c, "sfm_vis_behind_max_above_nn", -1.0)) >= 0)
        cache_path, loaded = None, False
        if os.environ.get("CITYGS_SFM_VIS_CACHE", "1") != "0" and names is not None and not _need_gnd:
            import hashlib
            h = hashlib.sha1()
            for fn in ("points3D.bin", "images.bin", "cameras.bin"):
                st = os.stat(os.path.join(sparse_dir, fn))
                h.update(f"{fn}:{st.st_size}:{st.st_mtime_ns};".encode())
            h.update(f"cell={g};rel=track>=3,err<1.5;v1;".encode())
            h.update("\n".join(sorted(names)).encode())
            cache_path = os.path.join(sparse_dir, "sfm_vis_cache", f"vis_{h.hexdigest()[:20]}.npz")
            if os.path.isfile(cache_path):
                try:
                    _t0c = time.time()
                    with np.load(cache_path, allow_pickle=False) as zf:
                        dmin16, dmax16, R, T, intr = zf["dmin"], zf["dmax"], zf["R"], zf["T"], zf["intr"]
                        sel_names = [str(x) for x in zf["names"]]; n_obs = int(zf["n_obs"])
                    loaded = True
                    print(f"[sfm-vis] 快取：讀 {cache_path}（{time.time() - _t0c:.1f} s）", flush=True)
                except Exception as e:
                    print(f"⚠⚠ [sfm-vis] 快取讀不到（{e}）=> 現場重建", flush=True)
        if not loaded:
            pts = read_points3D_binary(os.path.join(sparse_dir, "points3D.bin"))
            good = {pid: p.xyz for pid, p in pts.items() if len(p.image_ids) >= 3 and p.error < 1.5}
            ims = read_images_binary(os.path.join(sparse_dir, "images.bin"))
            cams = read_cameras_binary(os.path.join(sparse_dir, "cameras.bin"))
            sel = [im for im in ims.values() if names is None or im.name in names]
            if not sel:
                print("⚠⚠ [sfm-vis] 本塊訓練相機在 images.bin 裡一台都對不到 => sfm_vis 不會生效", flush=True)
                return
            Hmax = max(cams[im.camera_id].height for im in sel); Wmax = max(cams[im.camera_id].width for im in sel)
            Hc, Wc = (Hmax + g - 1) // g, (Wmax + g - 1) // g
            K = len(sel)
            dmin = np.full((K, Hc, Wc), np.inf, dtype=np.float32); dmax = np.full((K, Hc, Wc), -np.inf, dtype=np.float32)
            R = np.zeros((K, 3, 3), np.float32); T = np.zeros((K, 3), np.float32); intr = np.zeros((K, 6), np.float32)
            n_obs = 0
            for k, im in enumerate(sel):
                cam = cams[im.camera_id]; pr = cam.params
                fx, fy, cx, cy = (pr[0], pr[0], pr[1], pr[2]) if cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL") else (pr[0], pr[1], pr[2], pr[3])
                Rk = qvec2rotmat(im.qvec); R[k] = Rk; T[k] = im.tvec; intr[k] = (fx, fy, cx, cy, cam.width, cam.height)
                ids = [int(i) for i in im.point3D_ids if int(i) in good]
                if not ids:
                    continue
                P = np.array([good[i] for i in ids]) @ Rk.T + im.tvec
                z = P[:, 2]; m = z > 1e-6
                u = fx * P[m, 0] / z[m] + cx; v = fy * P[m, 1] / z[m] + cy; zz = z[m]
                inn = (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height)
                cu = (u[inn] // g).astype(int); cv = (v[inn] // g).astype(int); zz = zz[inn]
                np.minimum.at(dmin[k], (cv, cu), zz); np.maximum.at(dmax[k], (cv, cu), zz)
                n_obs += len(zz)
            empty0 = ~np.isfinite(dmin)
            dmin[empty0] = np.nan; dmax[empty0] = np.nan
            dmin16, dmax16 = dmin.astype(np.float16), dmax.astype(np.float16)
            sel_names = [im.name for im in sel]
            if cache_path is not None:
                try:
                    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                    tmp = cache_path + f".tmp{os.getpid()}.npz"
                    np.savez(tmp, dmin=dmin16, dmax=dmax16, R=R, T=T, intr=intr, names=np.array(sel_names), n_obs=np.int64(n_obs))
                    os.replace(tmp, cache_path)                                  # 兩個跑次同時建也安全（後寫的覆蓋、內容相同）
                    print(f"[sfm-vis] 快取：存 {cache_path}（{os.path.getsize(cache_path) / 2**20:.0f} MiB）", flush=True)
                except Exception as e:
                    print(f"⚠⚠ [sfm-vis] 快取存不了（{e}）=> 只影響下次的啟動時間", flush=True)
        K, Hc, Wc = dmin16.shape
        empty = np.isnan(dmin16)
        t = lambda a: torch.from_numpy(a).to(dev)
        self._vis = {"dmin": t(dmin16), "dmax": t(dmax16), "R": t(R), "T": t(T),
                     "fx": t(intr[:, 0]), "fy": t(intr[:, 1]), "cx": t(intr[:, 2]), "cy": t(intr[:, 3]), "W": t(intr[:, 4]), "H": t(intr[:, 5]),
                     "cell": g, "step": -1, "name2k": {nm: k for k, nm in enumerate(sel_names)}}
        _ab_nn = float(getattr(c, "sfm_vis_behind_max_above_nn", -1.0))
        if float(getattr(c, "sfm_vis_behind_max", 0.0) or 0.0) > 0 and (float(getattr(c, "sfm_vis_behind_max_above", -1.0)) >= 0 or _ab_nn >= 0):
            P = np.array(list(good.values()), dtype=np.float64).reshape(-1, 3)
            gc, above, unit = behind_above_params(c, P)
            lo2 = self._sfm_lo[:2].cpu().numpy().astype(np.float64)
            ext = np.array(self._sfm_grid.shape[:2]) * self._sfm_vox
            shp = np.ceil(ext / gc).astype(int)
            G = sfm_ground_grid(P, lo2, shp, gc)
            self._vis.update({"gnd": t(G), "gnd_lo": t(lo2.astype(np.float32)), "gnd_cell": gc, "above": above})
            fin = np.isfinite(G)
            print(f"[sfm-vis] 局部地面格 {shp[0]}x{shp[1]}（邊長 {gc:.4g}、5 格窗內 SfM z 10% 分位的最小值；{unit}）有值 {100 * fin.mean():.1f}%｜"
                  f"高度中位 {np.median(G[fin]) if fin.any() else float('nan'):.4g} => 落後上限只套離地 > {above:.4g}（場景單位）的顆粒", flush=True)
            if not fin.any():
                print("⚠⚠ [sfm-vis] 局部地面格全空 => 落後上限一顆都不會套（等於 v4）", flush=True)
        elif float(getattr(c, "sfm_vis_behind_max_above", -1.0)) >= 0 or _ab_nn >= 0:
            print("⚠⚠ [sfm-vis] sfm_vis_behind_max_above 設了但 sfm_vis_behind_max <= 0 => 沒有落後上限可套，高度條件不會生效", flush=True)
        print(f"[sfm-vis] ✅ 首次觸發：{K} 台本塊訓練相機、{n_obs:,} 個可靠 SfM 觀測、深度格 {Hc}x{Wc}（{g} px）、"
              f"有 SfM 的格 {100 * float((~empty).mean()):.1f}%；容差 {float(getattr(c, 'sfm_vis_px', 8.0)):g} 個像素足跡", flush=True)

    @torch.no_grad()
    def _sfm_dist(self, X: torch.Tensor) -> torch.Tensor:
        """離最近可靠 SfM 點的距離（場景單位；距離場外＝inf）。"""
        g = self._sfm_grid
        ci = torch.floor((X.float() - self._sfm_lo) / self._sfm_vox).long()
        shp = torch.tensor(g.shape, device=X.device)
        ok = ((ci >= 0) & (ci < shp)).all(dim=-1)
        d = torch.full((X.shape[0],), float("inf"), device=X.device)
        c = ci[ok]
        d[ok] = g[c[:, 0], c[:, 1], c[:, 2]].float() * self._sfm_q
        return d

    # ────────── ★ 11-17 規格 6：錨定的海面層與海面格上的非母點
    def _sea_setup(self, gaussian_model) -> None:
        import numpy as np
        c = self.config; self._sea_ready = True
        dev = gaussian_model.gaussians["means"].device
        ob = np.load(str(c.sea_layer_obj))
        self._sea_n = torch.tensor(ob["n"], dtype=torch.float32, device=dev); self._sea_c = float(ob["c"])
        self._sea_org = torch.tensor(ob["origin"], dtype=torch.float32, device=dev)
        self._sea_e1 = torch.tensor(ob["e1"], dtype=torch.float32, device=dev); self._sea_e2 = torch.tensor(ob["e2"], dtype=torch.float32, device=dev)
        self._sea_g = float(ob["g"]); self._sea_keys = torch.tensor(np.sort(ob["keys"]), dtype=torch.long, device=dev); self._sea_base = int(ob["base"])
        # ★ 11-18 v4 遠海分層（make_sea_object --far_levels）：各層格鍵值（邊長 g·2^L）與每顆鋪磚自己的邊長；舊檔沒有 => None（逐位元相同）
        self._sea_far = [(self._sea_g * 2 ** int(L), torch.tensor(np.sort(ob[f"far_keys_{int(L)}"]), dtype=torch.long, device=dev))
                         for L in (ob["far_L"].tolist() if "far_L" in ob.files else [])]
        self._sea_tg = torch.tensor(ob["tile_g"], dtype=torch.float32, device=dev) if "tile_g" in ob.files else None
        # ★ 11-18 v4b 外推海面磚（make_sea_object --far_fill）：訓練鏡頭看不到 => 沒有梯度，位置／法向／尺度（＝格邊長）／不透明度（0.995）全固定
        self._sea_frz = torch.tensor(ob["tile_frozen"], dtype=torch.bool, device=dev) if "tile_frozen" in ob.files and bool(ob["tile_frozen"].any()) else None
        # ★ 11-18 v6：外推磚的外觀（SH）沿用最近 k 顆非固定海面磚的平均（make_sea_object 的 fill_nb；每 8 步更新）
        self._sea_fnb = torch.tensor(ob["fill_nb"], dtype=torch.long, device=dev) if "fill_nb" in ob.files and self._sea_frz is not None else None
        # ★ 11-18 v7：外推磚固定抄一顆隨機觀測磚的顏色（DC；高階 SH 歸 0）；外推格也算海面格（浮塊收回用）
        self._sea_fsrc = torch.tensor(ob["fill_src"], dtype=torch.long, device=dev) if "fill_src" in ob.files and self._sea_frz is not None else None
        if "fill_keys" in ob.files and len(ob["fill_keys"]):
            self._sea_far = list(self._sea_far) + [(self._sea_g, torch.tensor(np.sort(ob["fill_keys"]), dtype=torch.long, device=dev))]
        self._sea_ntile = int(ob["tiles"].shape[0]) if "tiles" in ob.files else 0
        f = str(getattr(c, "sea_layer_file", "") or "")
        if not f:
            print(f"[sea] 只開非母點（sea_noparent）：海面格 {len(ob['keys']):,}、鋪磚邊長 {self._sea_g * 100:.2f} m", flush=True)
            return
        flags = np.load(f)
        N = gaussian_model.gaussians["means"].shape[0]
        if flags.shape[0] != N:
            print(f"⚠⚠ [sea] 海面層標記 {f} 有 {flags.shape[0]:,} 列，但模型有 {N:,} 顆 => 對不上，中止（不要靜默當成沒有海面層）", flush=True)
            raise RuntimeError("sea_layer_file 列數與起點顆數不符")
        idx = torch.nonzero(torch.from_numpy(flags.astype(bool)), as_tuple=True)[0].to(dev)
        if self._sea_tg is not None and self._sea_tg.numel() != idx.numel():
            print(f"⚠⚠ [sea] 海面物件的鋪磚 {self._sea_tg.numel():,} 顆，但起點標記 {idx.numel():,} 列 => 起點不是用這個海面物件產的，中止", flush=True)
            raise RuntimeError("sea tile_g 與起點海面層列數不符")
        self._sea = torch.full((N,), -1, dtype=torch.long, device=dev); self._sea[idx] = torch.arange(idx.numel(), device=dev)
        self._sea_xyz = gaussian_model.gaussians["means"].detach()[idx].clone()
        print(f"[sea] ✅ 海面層 {idx.numel():,} 顆（起點 {N:,}）｜平面法向與世界 z 夾角 {float(torch.rad2deg(torch.arccos(self._sea_n[2].abs().clamp(max=1)))):.2f}°｜"
              f"鋪磚邊長 {self._sea_g * 100:.2f} m｜尺度夾在 [{c.sea_layer_scale_min}, {c.sea_layer_scale_max}] x 邊長", flush=True)
        if self._sea_far:
            print(f"[sea] ✅ 遠海分層：" + "、".join(f"邊長 {gL * 100:.1f} m {k.numel():,} 格" for gL, k in self._sea_far)
                  + f"｜尺度依每顆自己的邊長夾", flush=True)
        if self._sea_frz is not None:
            print(f"[sea] ✅ 外推海面磚 {int(self._sea_frz.sum()):,} 顆（訓練鏡頭看不到；尺度＝格邊長、不透明度 0.995 固定）", flush=True)

    def _sea_all(self, n: int):
        t = getattr(self, "_sea", None)
        return (t >= 0) if t is not None and t.shape[0] == n else None

    def _sh_narrow_step(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """sh_narrow_kappa：累加畫面內顆粒的觀看方向，集中度高（角度範圍窄）的高階 SH 收縮。"""
        c = self.config
        g = gaussian_model.gaussians
        if "shs_rest" not in g:
            return
        cam = batch[0]
        X = g["means"].detach()
        N = X.shape[0]; dev = X.device
        vf = outputs.get("visibility_filter") if isinstance(outputs, dict) else None
        if vf is None or vf.shape[0] != N:
            if not getattr(self, "_shn_warned", False):
                self._shn_warned = True
                print("⚠⚠ [sh-narrow] 拿不到 visibility_filter（或長度不符）=> 這一步不做", flush=True)
            return
        S = getattr(self, "_shn_s", None); K = getattr(self, "_shn_k", None)
        if S is None or S.shape[0] != N or S.dim() != 2:
            S = torch.zeros(N, 3, device=dev); self._shn_s = S
        if K is None or K.shape[0] != N:
            K = torch.zeros(N, device=dev); self._shn_k = K
        ev = max(1, int(getattr(c, "sh_narrow_every", 4) or 1))
        with torch.no_grad():
            visf = vf.reshape(-1).float()
            gm = float(c.sh_narrow_decay) ** ev
            S.mul_(gm); K.mul_(gm)
            d = cam.camera_center.to(dev).float()[None] - X.float()
            d = d * (visf / d.norm(dim=-1).clamp_min(1e-9))[:, None]
            S.add_(d); K.add_(visf)
            R = torch.where(K >= 2, S.norm(dim=-1) / K.clamp_min(1e-6), torch.ones_like(K)).clamp(0, 1)
            r0 = float(c.sh_narrow_r0)
            w = ((R - r0) / max(1 - r0, 1e-6)).clamp(0, 1) * visf
            rest = g["shs_rest"]
            if float(c.sh_narrow_kappa or 0.0) > 0:
                rest.mul_(((1 - float(c.sh_narrow_kappa) * w) ** ev).to(rest.dtype).view(-1, *([1] * (rest.dim() - 1))))
            vis = visf > 0
        first = not getattr(self, "_shn_announced", False)
        if first or global_step % 2000 == 0:
            self._shn_announced = True
            with torch.no_grad():
                nv = int(vis.sum()); rn = rest.detach().flatten(1).norm(dim=-1)
                nar = vis & (w > 0.5); wid = vis & (w == 0)
                print(f"[sh-narrow] {'✅ 首次觸發 ' if first else ''}step {global_step}：畫面內 {nv:,}／{N:,}｜角度窄（w > 0.5）{100 * float(nar.sum()) / max(nv, 1):.1f}%、"
                      f"不收縮（w = 0）{100 * float(wid.sum()) / max(nv, 1):.1f}%｜高階 SH 範數中位 窄 {float(rn[nar].median()) if bool(nar.any()) else float('nan'):.4f}、"
                      f"寬 {float(rn[wid].median()) if bool(wid.any()) else float('nan'):.4f}｜kappa {c.sh_narrow_kappa:g}、r0 {c.sh_narrow_r0:g}", flush=True)

    def _sea_restore(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """每步結束：海面層的位置還原到格心、法向固定為平面法向（面內轉角照學）、尺度夾在界內。"""
        from .merge_ops import _qmat, _mat2q
        # ★ 11-18 海面層索引快取（逐位元相同）：原本每步 nonzero（GPU→CPU 同步）重找；改成 _sea 換物件或被就地改過（_version）才重找。
        #   持有被快取的那個張量本身 => 位址不會被回收再用，不會誤判成沒變。實測（b1 增生期）每步收尾 hooks 1.36 -> 2.27 ms 的大部分在這裡。
        t = getattr(self, "_sea", None)
        if t is None or t.shape[0] != gaussian_model.n_gaussians:
            return
        ck = getattr(self, "_sea_sel_ck", None)
        if ck is not None and ck[0] is t and ck[1] == t._version:
            sel, fsel, t2r = ck[2], ck[3], ck[4]
        else:
            sel = torch.nonzero(t >= 0, as_tuple=True)[0]
            fz = getattr(self, "_sea_frz", None)
            fsel = sel[fz[t[sel]]] if fz is not None else None
            t2r = None
            if getattr(self, "_sea_fnb", None) is not None or getattr(self, "_sea_fsrc", None) is not None:   # 鋪磚序號 -> 模型列（被刪的磚＝-1）
                t2r = torch.full((max(self._sea_ntile, int(t.max()) + 1),), -1, dtype=torch.long, device=t.device); t2r[t[sel]] = sel
            self._sea_sel_ck = (t, t._version, sel, fsel, t2r)
        if sel.numel() == 0:
            return
        g = gaussian_model.gaussians; c = self.config
        first = not getattr(self, "_sea_announced", False)
        report = first or global_step % 2000 == 0
        with torch.no_grad():
            tgt = self._sea_xyz[t[sel]].to(g["means"].dtype)
            disp = (g["means"][sel] - tgt).norm(dim=-1) if report else None
            g["means"][sel] = tgt
            q = g["rotations"][sel]; R = _qmat(q.float())
            n = self._sea_n
            t1 = R[:, :, 0] - (R[:, :, 0] @ n)[:, None] * n[None]
            nn_ = t1.norm(dim=-1, keepdim=True)
            t1 = torch.where(nn_ > 1e-6, t1 / nn_.clamp_min(1e-12), self._sea_e1[None].expand_as(t1))
            t2 = torch.cross(n[None].expand_as(t1), t1, dim=-1)
            qn = _mat2q(torch.stack([t1, t2, n[None].expand_as(t1)], -1))
            qn = torch.where(((qn * q.float()).sum(-1, keepdim=True) < 0), -qn, qn)
            g["rotations"][sel] = qn.to(q.dtype)
            sc = g["scales"][sel]
            tg = getattr(self, "_sea_tg", None)
            if tg is None:
                lo = math.log(float(c.sea_layer_scale_min) * self._sea_g); hi = math.log(float(c.sea_layer_scale_max) * self._sea_g)
            else:                                               # v4 遠海分層：每顆依自己的邊長夾
                lg = torch.log(tg[t[sel]]).to(sc.dtype)[:, None]
                lo = lg + math.log(float(c.sea_layer_scale_min)); hi = lg + math.log(float(c.sea_layer_scale_max))
            if report:
                at_lo = (sc <= lo).float().mean(); at_hi = (sc >= hi).float().mean()
            g["scales"][sel] = sc.clamp(lo, hi) if tg is None else torch.minimum(torch.maximum(sc, lo), hi)
            if fsel is not None and fsel.numel():               # 外推海面磚：尺度＝sea_fill_scale x 格邊長、不透明度 0.995（固定）
                g["scales"][fsel] = torch.log(tg[t[fsel]] * float(getattr(c, "sea_fill_scale", 1.0) or 1.0)).to(g["scales"].dtype)[:, None].expand(-1, g["scales"].shape[1])
                g["opacities"][fsel] = math.log(0.995 / 0.005)
                fsrc = getattr(self, "_sea_fsrc", None)
                if fsrc is not None and t2r is not None and global_step % 8 == 0:
                    nf0 = self._sea_ntile - fsrc.shape[0]
                    frows = t2r[nf0 + torch.arange(fsrc.shape[0], device=fsrc.device)]; rsrc = t2r[fsrc]; okm = (frows >= 0) & (rsrc >= 0)
                    if "shs_dc" in g:
                        g["shs_dc"][frows[okm]] = g["shs_dc"][rsrc[okm]]
                    if "shs_rest" in g:
                        g["shs_rest"][frows[okm]] = 0
                    if "tex" in g:                                   # ★ 11-28 面內亮度漸變：海面磚不帶漸變
                        g["tex"][frows[okm]] = 0
                fnb = getattr(self, "_sea_fnb", None)
                if fnb is not None and t2r is not None and global_step % 8 == 0:
                    nf0 = self._sea_ntile - fnb.shape[0]
                    frows = t2r[nf0 + torch.arange(fnb.shape[0], device=fnb.device)]; rnb = t2r[fnb]; okm = (rnb >= 0) & (frows[:, None] >= 0)
                    for key in ("shs_dc", "shs_rest"):
                        if key not in g:
                            continue
                        P = g[key]; v = P[rnb.clamp_min(0)]
                        w = okm.to(v.dtype).view(*okm.shape, *([1] * (v.dim() - 2)))
                        mean = (v * w).sum(1) / w.sum(1).clamp_min(1)
                        fr = frows >= 0
                        P[frows[fr]] = mean[fr].to(P.dtype)
        if report:
            self._sea_announced = True
            o = torch.sigmoid(g["opacities"][sel].float()).reshape(-1)
            print(f"[sea] {'✅ 首次觸發' if first else '　'} step {global_step}：海面層 {sel.numel():,} 顆｜不透明度中位 {float(o.median()):.2f}、< 0.5 佔 {100 * float((o < 0.5).float().mean()):.1f}%｜"
                  f"尺度碰下限 {100 * float(at_lo):.1f}%、碰上限 {100 * float(at_hi):.1f}%｜還原位移中位 {float(disp.median()) * 100:.3f} m", flush=True)

    def _sea_insea(self, P):
        """平面上的點（已扣掉 org、在平面內）落在海面格；有遠海分層時任何一層都算。沒有遠海 => 與原本逐位元相同。"""
        i = torch.floor(P @ self._sea_e1 / self._sea_g).long(); j = torch.floor(P @ self._sea_e2 / self._sea_g).long()
        insea = torch.isin(i * self._sea_base + j, self._sea_keys)
        for gL, kL in getattr(self, "_sea_far", None) or []:
            i = torch.floor(P @ self._sea_e1 / gL).long(); j = torch.floor(P @ self._sea_e2 / gL).long()
            insea = insea | torch.isin(i * self._sea_base + j, kL)
        return insea

    def _sea_off_plane(self, X, idx):
        """中心投到平面落在海面格、離平面超過 k x 自己像素長度（px_floor 快取）的顆粒（bool）；拿不到像素長度的不算。"""
        n = self._sea_n; d = X.float() @ n - self._sea_c
        P = X.float() - d[:, None] * n[None] - self._sea_org[None]
        insea = self._sea_insea(P)
        fl = getattr(self, "_pxf_log", None); kap = float(getattr(self.config, "px_floor", 0.0) or 0.0)
        if fl is None or kap <= 0 or fl.shape[0] != getattr(self, "_sea_nall", fl.shape[0]):
            return torch.zeros_like(insea)
        pl = torch.exp(fl[idx] if idx is not None else fl).float() / kap
        return insea & torch.isfinite(pl) & (d.abs() > float(getattr(self.config, "sea_noparent_k", 3.0)) * pl)

    def _sea_floater_mask(self, gaussian_model, step: int):
        """規格 6 v2 B：海面格上方、高出平面 > sea_floater_h·g、離可靠 SfM > sea_floater_sfm·g 的顆粒（bool [N]）；關或沒有海面物件 => None。"""
        kh = float(getattr(self.config, "sea_floater_h", -1.0) or -1.0)
        if kh <= 0 or not getattr(self, "_sea_ready", False) or getattr(self, "_sea_n", None) is None:
            return None
        import numpy as np
        X = gaussian_model.gaussians["means"].detach(); N = X.shape[0]
        n = self._sea_n; d = X.float() @ n - self._sea_c
        cand = d > kh * self._sea_g
        kb = float(getattr(self.config, "sea_floater_below", -1.0) or -1.0)
        if kb > 0:                                              # v7：水面下的也收
            cand = cand | (d < -kb * self._sea_g)
        sm = self._sea_all(N)
        if sm is not None:
            cand = cand & ~sm
        out = torch.zeros(N, dtype=torch.bool, device=X.device)
        idx = torch.nonzero(cand, as_tuple=True)[0]
        n_land = 0
        if idx.numel():
            P = X[idx].float() - d[idx, None] * n[None] - self._sea_org[None]
            keep = self._sea_insea(P)
            if kb > 0 and bool(getattr(self.config, "sea_floater_below_anywhere", False)):
                land = (d[idx] < -kb * self._sea_g) & ~keep        # 水面下、不在海面格（陸地底下）
                n_land = int(land.sum()); keep = keep | land
            idx = idx[keep]
        n_far = 0
        if idx.numel():
            tr = getattr(self, "_sea_sfm_tree", None)
            if tr is None:
                import os
                from scipy.spatial import cKDTree
                pl = self._pl_ref() if getattr(self, "_pl_ref", None) is not None else None
                root = pl.trainer.datamodule.hparams["path"]
                f = next((x for x in (os.path.join(root, "sparse", "0", "points3D.bin"), os.path.join(root, "sparse", "points3D.bin")) if os.path.isfile(x)), None)
                if f is None:
                    print("⚠⚠ [sea-floater] 找不到 points3D.bin => 不收回（關掉）", flush=True)
                    self.config.sea_floater_h = -1.0
                    return None
                S_ = self._reliable_sfm(f)
                kw = float(getattr(self.config, "sea_floater_excl_water", -1.0) or -1.0)
                if kw > 0 and len(S_):                              # ★ 11-19 水面上的 SfM 點不當保護（它們就是水面本身）
                    St = torch.from_numpy(S_).to(X.device).float()
                    hs = St @ n - self._sea_c
                    Ps = St - hs[:, None] * n[None] - self._sea_org[None]
                    wat = ((hs.abs() <= kw * self._sea_g) & self._sea_insea(Ps)).cpu().numpy()
                    print(f"[sea-floater] ✅ 保護用可靠 SfM 拿掉水面上的點（海面格內、離水面 <= {kw:g} 格）{int(wat.sum()):,}／{len(S_):,}", flush=True)
                    S_ = S_[~wat]
                tr = self._sea_sfm_tree = cKDTree(S_)
            dist, _ = tr.query(X[idx].double().cpu().numpy())
            far = torch.from_numpy(dist > float(getattr(self.config, "sea_floater_sfm", 10.0)) * self._sea_g).to(X.device)
            out[idx[far]] = True; n_far = int(far.sum())
        tot = getattr(self, "_sea_floater_total", 0) + n_far; self._sea_floater_total = tot
        if not getattr(self, "_sea_floater_announced", False) or n_far > 0:
            print(f"[sea-floater] {'✅ 首次觸發 ' if not getattr(self, '_sea_floater_announced', False) else '　'}step {step}：海面格上方 > {kh:g} 格距"
                  f"（{kh * self._sea_g * 100:.1f} m）的 {int(idx.numel()):,} 顆中，離 SfM > {getattr(self.config, 'sea_floater_sfm', 10.0):g} 格距的 {n_far:,} 顆收回（累計 {tot:,}）"
                  + (f"｜其中陸地底下的候選 {n_land:,}" if bool(getattr(self.config, "sea_floater_below_anywhere", False)) else ""), flush=True)
            self._sea_floater_announced = True
        return out

    def _sea_probs(self, gaussian_model, probs, indices=None):
        if not getattr(self, "_sea_ready", False):
            return probs
        N = gaussian_model.gaussians["means"].shape[0]
        sm = self._sea_all(N)
        z = torch.zeros(probs.shape[0], dtype=torch.bool, device=probs.device)
        if sm is not None:
            z = sm if indices is None else sm[indices]
            if z.shape[0] != probs.shape[0]:
                return probs
        n_sea = int(z.sum()); n_off = 0
        if bool(getattr(self.config, "sea_noparent", False)):
            X = gaussian_model.gaussians["means"]; X = X if indices is None else X[indices]
            if X.shape[0] == probs.shape[0]:
                self._sea_nall = N
                off = self._sea_off_plane(X, indices) & ~z; n_off = int(off.sum()); z = z | off
        if n_sea + n_off == 0:
            return probs
        tot = float(probs.sum().clamp_min(1e-30)); m0 = float(probs[z].sum()) / tot
        out = probs.masked_fill(z, 0)
        step = int(getattr(self, "_ip_step", 0)); first = not getattr(self, "_seap_announced", False)
        if first or step // 2000 != getattr(self, "_seap_last", -1):
            self._seap_announced = True; self._seap_last = step // 2000
            print(f"[sea-probs] {'✅ 首次觸發' if first else '　'} step {step}：{'搬家' if indices is not None else '增生'}抽母點，海面層 {n_sea:,}、"
                  f"海面格上離開平面的 {n_off:,} 顆不當母點（原本佔抽樣機率 {100 * m0:.2f}%）", flush=True)
        return out

    def _anchor_all(self, n: int):
        a = getattr(self, "_anchor", None)
        return (a >= 0) if a is not None and a.shape[0] == n else None

    def _anchor_lock_mask(self, n: int):
        """要保護的 SfM 錨點（只有鎖定模式；追蹤模式回 None）。"""
        return self._anchor_all(n) if bool(getattr(self.config, "sfm_lock", False)) else None

    def _anchor_mask(self, n: int):
        """要保護的顆粒＝SfM 錨點（鎖定模式）∪ 海面層（★ 11-17 規格 6）；都沒有 => None（所有豁免都不生效）。"""
        am = self._anchor_lock_mask(n); sm = self._sea_all(n)
        if sm is None:
            return am
        return sm if am is None else (am | sm)

    def _sfm_restore(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """每步結束（optimizer step 與 MCMC 雜訊之後）把錨點位置還原。"""
        am = self._anchor_lock_mask(gaussian_model.n_gaussians)
        if am is None:
            return
        sel = torch.nonzero(am, as_tuple=True)[0]
        if sel.numel():
            with torch.no_grad():
                m = gaussian_model.gaussians["means"]
                m[sel] = self._anchor_xyz[self._anchor[sel]].to(m.dtype)

    def _anchor_exclude(self, dead_mask, gaussian_model):
        """錨點不准被搬家／拿去補洞；但參數變成非有限的錨點解除鎖定（不然 NaN 會永遠留著）。"""
        am = self._anchor_mask(dead_mask.shape[0])
        if am is None or not bool((dead_mask & am).any()):
            return dead_mask
        g = gaussian_model.gaussians
        fin = torch.isfinite(g["scales"]).all(-1) & torch.isfinite(g["means"]).all(-1) & torch.isfinite(g["opacities"]).all(-1)
        rel = am & ~fin
        if bool(rel.any()):
            if getattr(self, "_anchor", None) is not None and self._anchor.shape[0] == rel.shape[0]:
                self._anchor[rel] = -1
            if getattr(self, "_sea", None) is not None and self._sea.shape[0] == rel.shape[0]:
                self._sea[rel] = -1
            print(f"[sfm-lock] ⚠ {int(rel.sum()):,} 顆錨點／海面層參數非有限 => 解除鎖定、照常搬家", flush=True)
        return dead_mask & ~(am & fin)

    def _geom_gate_probs(self, gaussian_model, probs, indices=None):
        probs = super()._geom_gate_probs(gaussian_model, probs, indices)
        probs = self._sfm_birth_probs(gaussian_model, probs, indices)
        probs = self._sfm_vis_probs(gaussian_model, probs, indices)
        probs = self._behind_price_probs(gaussian_model, probs, indices)
        probs = self._sea_probs(gaussian_model, probs, indices)
        return self._round2_probs(gaussian_model, probs, indices)

    # ────────── 兩輪流程（round2_*；規格 4 §1，2026-11-12）
    def _r2_on(self) -> bool:
        return int(getattr(self.config, "round2_from", 0) or 0) > 0

    def _growing(self, step: int) -> bool:
        """這一步在不在增生期（第一輪 < densify_until_iter；開兩輪時再加第二輪的 [round2_from, round2_densify_until)）。"""
        if step < int(self.config.densify_until_iter):
            return True
        if self._r2_on():
            return int(self.config.round2_from) <= step < int(getattr(self.config, "round2_densify_until", 0) or 0)
        return False

    def _grow_end(self, step: int) -> int:
        """目前這段增生期的結束步（morton 重排在每段增生期最後一次事件補一次）。"""
        if self._r2_on() and step >= int(self.config.densify_until_iter):
            return int(getattr(self.config, "round2_densify_until", 0) or 0)
        return int(self.config.densify_until_iter)

    @torch.no_grad()
    def _round2_tick(self, gaussian_model, step: int) -> None:
        """每步：第一輪的名額（_round_cut，add_new_gs 從 cap_max 扣掉）；第一次到 S1 時定表面顆粒；第二輪每 2000 步印狀態。"""
        c = self.config
        s1 = int(c.round2_from)
        n = gaussian_model.n_gaussians
        self._round_cut = int(round((1.0 - float(c.round2_cap_frac)) * int(c.cap_max))) if step < s1 else 0
        if step < s1:
            return
        dev = gaussian_model.gaussians["means"].device
        if getattr(self, "_r2_surf", None) is None:
            o = gaussian_model.get_opacities().reshape(-1)
            st = getattr(gaussian_model, "_trim_state", None) or {}
            vl = st.get("Vlast")
            if vl is not None and vl.shape[0] == n:
                surf = (o > float(c.round2_surface_opacity)) & (vl > 0)
                why = f"o > {float(c.round2_surface_opacity):g} 且上一個 V/C 窗口有出力（Vlast > 0：{int((vl > 0).sum()):,}）"
            else:
                surf = o > float(c.round2_surface_opacity)
                why = (f"⚠⚠ 沒有 Vlast（{'長度 ' + str(vl.shape[0]) + ' ≠ N' if vl is not None else '沒存'}）=> 只用 o > {float(c.round2_surface_opacity):g}")
            self._r2_surf = surf.clone()
            self._r2_born = torch.zeros(n, dtype=torch.bool, device=dev)
            self._r2_p0 = torch.zeros(n, 3, dtype=torch.float32, device=dev)
            self._r2_n0 = torch.zeros(n, 3, dtype=torch.float32, device=dev)
            self._r2_births = 0
            cap = int(c.cap_max) - int(getattr(self, "_cap_cut", 0) or 0)
            print(f"[round2] ✅ 首次觸發 step {step}（S1）：表面顆粒 {int(surf.sum()):,}／{n:,}（{100 * float(surf.float().mean()):.1f}%；{why}）｜"
                  f"此刻不透明（o > 0.5）{100 * float((o > 0.5).float().mean()):.1f}%｜名額 cap {cap:,} − N {n:,} = {max(cap - n, 0):,}｜"
                  f"增生到 {int(c.round2_densify_until):,}｜{'⚠ 拆因：不限母點、不限平面' if bool(getattr(c, 'round2_free', False)) else '母點只限表面＋第二輪出生、出生後只准沿平面移動'}",
                  flush=True)
        elif step % 2000 == 0:
            o = gaussian_model.get_opacities().reshape(-1)
            b = self._r2_born if self._r2_born.shape[0] == n else torch.zeros(n, dtype=torch.bool, device=dev)
            nb = int(b.sum())
            semi = int((b & (o > 0.05) & (o < 0.5)).sum())
            hold = getattr(self, "_r2_hold_ratio", None)
            print(f"[round2] step {step}：第二輪出生累計 {int(getattr(self, '_r2_births', 0)):,}、現存 {nb:,}（其中半透明 0.05<o<0.5 {100 * semi / max(nb, 1):.1f}%）｜"
                  f"N {n:,}｜表面顆粒現存 {int(self._r2_surf.sum()) if self._r2_surf.shape[0] == n else -1:,}"
                  + (f"｜上一步位移被面內限制擋下 {100 * hold:.1f}%（法向分量／總位移）" if hold is not None else ""), flush=True)

    @staticmethod
    def _vlast_extend(gaussian_model, n0: int, n1: int) -> None:
        """★ 11-12 兩輪流程：renderer 在 trim 存的 `_trim_state["Vlast"]` 跟著新增的顆粒在尾端補 0（新生的在上一個窗口沒出力）。
        沒補的話長度落後 N，之後的剪枝（`_prune_points` 只同步長度等於 N 的）就跳過它 => S1 時對不上（11-12 lab R b1 實際發生，退回只看 o > 0.5）。
        只動 Vlast（沒開兩輪流程就沒有這個鍵）=> 關的時候逐位元不變。"""
        st = getattr(gaussian_model, "_trim_state", None)
        vl = st.get("Vlast") if st else None
        if vl is not None and torch.is_tensor(vl) and vl.shape[0] == n0 and n1 > n0:
            st["Vlast"] = torch.cat([vl, torch.zeros(n1 - n0, dtype=vl.dtype, device=vl.device)])

    def _round2_probs(self, gaussian_model, probs, indices=None):
        """第二輪：母點只能是表面顆粒或第二輪出生的（round2_free 時不限）。"""
        surf = getattr(self, "_r2_surf", None)
        if surf is None or bool(getattr(self.config, "round2_free", False)):
            return probs
        born = getattr(self, "_r2_born", None)
        n = gaussian_model.n_gaussians
        if surf.shape[0] != n or born is None or born.shape[0] != n:
            if not getattr(self, "_r2_len_warned", False):
                self._r2_len_warned = True
                print(f"⚠⚠ [round2] 表面標記長度 {surf.shape[0]:,} ≠ N {n:,} => 這次不限母點（同步漏了？）", flush=True)
            return probs
        ok = surf | born
        ok = ok if indices is None else ok[indices]
        out = probs * ok.to(probs.dtype)
        if float(out.sum()) <= 0:
            if not getattr(self, "_r2_zero_warned", False):
                self._r2_zero_warned = True
                print("⚠⚠ [round2] 可當母點的顆粒機率全是 0 => 這次不限（不然 multinomial 會壞）", flush=True)
            return probs
        return out

    def _r2_birth(self, gaussian_model, idx: torch.Tensor) -> None:
        """第二輪出生（搬家或新增）：記成第二輪出生（之後也可以當母點）；不是拆因臂時記下出生位置與法向（之後只准沿這個平面移動）。"""
        if idx.numel() == 0 or self._r2_born.shape[0] != gaussian_model.n_gaussians:
            return
        self._r2_born[idx] = True
        self._r2_surf[idx] = False
        self._r2_births = int(getattr(self, "_r2_births", 0)) + int(idx.numel())
        if not bool(getattr(self.config, "round2_free", False)):
            from internal.metrics.geom_gate import quat_normals
            g = gaussian_model.gaussians
            self._r2_p0[idx] = g["means"][idx].detach().float()
            self._r2_n0[idx] = quat_normals(g["rotations"][idx].detach().float())

    @torch.no_grad()
    def _r2_plane_hold(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """on_train_batch_end（optimizer step 與 MCMC 雜訊之後）：第二輪出生的顆粒投影回出生平面 p ← p − ((p − p0)·n0) n0（其他顆粒 n0＝0，不動）。"""
        n0 = getattr(self, "_r2_n0", None)
        m = gaussian_model.gaussians["means"]
        if n0 is None or n0.shape[0] != m.shape[0]:
            return
        p0 = self._r2_p0
        d = ((m.float() - p0) * n0).sum(-1, keepdim=True)
        if global_step % 2000 == 0:
            prev = getattr(self, "_r2_prev", None)
            if prev is not None and prev.shape == m.shape:
                b = n0.norm(dim=-1) > 0
                mv = (m.float() - prev)[b]
                tot = float(mv.norm(dim=-1).sum())
                self._r2_hold_ratio = float(((mv * n0[b]).sum(-1).abs()).sum()) / max(tot, 1e-30)
        m.sub_((d * n0).to(m.dtype))
        if (global_step + 1) % 2000 == 0:
            self._r2_prev = m.detach().float().clone()

    def _behind_price_probs(self, gaussian_model, probs, indices=None):
        """★ 11-11 規格 2 §3 B2（config.sample_behind_price）。沒有帳（還沒到有上限圖的步）=> 不乘、印一次 ⚠⚠。"""
        lam = float(getattr(self.config, "sample_behind_price", 0.0) or 0.0)
        if lam <= 0:
            return probs
        st = getattr(gaussian_model, "_trim_state", None) or {}
        n = gaussian_model.n_gaussians
        Vc, Vb = st.get("BVc"), st.get("BVb")
        if Vc is None or Vb is None or Vc.shape[0] > n or Vb.shape[0] != Vc.shape[0]:
            if not getattr(self, "_sbp_warned", False):
                self._sbp_warned = True
                print("⚠⚠ [behind-price-sampling] 還沒有落後計價的帳（renderer 沒在有上限圖的步記帳？metric 沒開 depth_cap_reg／hole_fill_demand？）=> 這次不乘", flush=True)
            return probs
        if Vc.shape[0] < n:                                                   # 新顆粒接在尾端 => 沒帳＝ρ 0
            z = torch.zeros(n - Vc.shape[0], device=Vc.device, dtype=Vc.dtype)
            Vc, Vb = torch.cat([Vc, z]), torch.cat([Vb, z])
        from internal.renderers.sep_depth_trim_2dgs_renderer import behind_price_factor, flat_mask
        _fl = float(getattr(self.config, "behind_price_flat", 0.0) or 0.0)
        fac, rho, ok = behind_price_factor(Vc, Vb, lam, float(getattr(self.config, "behind_price_evidence", 0.1)), 0.01,
                                           only=flat_mask(gaussian_model.get_rotations(), _fl) if _fl > 0 else None)
        f = fac if indices is None else fac[indices]
        if f.shape[0] != probs.shape[0]:
            return probs
        if not getattr(self, "_sbp_announced", False):
            self._sbp_announced = True
            print(f"[behind-price-sampling] ✅ 首次觸發：λ {lam:g}｜有證據 {100 * float(ok.float().mean()):.1f}%、ρ>0.5 {100 * float((ok & (rho > 0.5)).float().mean()):.2f}%"
                  f"｜抽樣機率被壓到 < 0.5 倍的 {int((fac < 0.5).sum()):,}／{n:,} 顆", flush=True)
        return probs * f.to(probs.dtype)

    @torch.no_grad()
    def _sfm_vis_classify(self, X, pick):
        """一次視線一致性投票＋判準（pick＝用哪幾台相機）。判準同 v4；設了 sfm_vis_behind_max（＋高度條件）就套 BH、設了 sfm_vis_side_r 就套單側排除。
        回傳 (浮塊, 地下, 有證據的相機數（不排除落後太多的）, 視野內相機數)，都是 [N]。sfm_vis 的增生壓制與 merge_vis_under 共用這一份判準。"""
        c = self.config
        vis = self._vis
        bmm = None
        if vis.get("gnd") is not None:
            Xd = X.detach().float()
            bmm = (Xd[:, 2] - sfm_ground_lookup(Xd, vis["gnd"], vis["gnd_lo"], vis["gnd_cell"])) > float(vis["above"])
            vis["bm_frac"] = float(bmm.float().mean())
        self._vis_bmm = bmm                                                              # merge_vis_under_ground 用（離地 > above）
        _side_r = float(getattr(c, "sfm_vis_side_r", -1.0))
        f = sfm_vis_votes(X.detach().float(), vis["R"][pick], vis["T"][pick], vis["fx"][pick], vis["fy"][pick], vis["cx"][pick],
                                         vis["cy"][pick], vis["W"][pick], vis["H"][pick], vis["dmin"][pick], vis["dmax"][pick],
                                         vis["cell"], float(getattr(c, "sfm_vis_px", 8.0)),
                                         behind_max=float(getattr(c, "sfm_vis_behind_max", 0.0) or 0.0), return_cover_all=True,
                                         behind_max_mask=bmm, return_side=_side_r >= 0)
        if _side_r >= 0:
            f, b, cn, iv, cv, side = f
        else:
            f, b, cn, iv, cv = f
        floater = (f >= int(getattr(c, "sfm_vis_free_min", 2))) & (f.float() >= float(getattr(c, "sfm_vis_free_frac", 0.0) or 0.0) * cv.float())
        under = (cn >= int(getattr(c, "sfm_vis_behind_min", 3))) & (b.float() >= float(getattr(c, "sfm_vis_behind_frac", 0.9)) * cn.float()) \
            & (cn.float() >= float(getattr(c, "sfm_vis_rep", 0.0) or 0.0) * iv.float())
        if _side_r >= 0:
            one_side = under & (side >= _side_r) & (cn.float() < float(getattr(c, "sfm_vis_side_rep", 0.25)) * iv.float())
            vis["side_ex"] = int(one_side.sum()); vis["side_un0"] = int(under.sum())
            under = under & ~one_side
        return floater, under, cv, iv

    @torch.no_grad()
    def _merge_vis_under(self, gaussian_model, optimizers, global_step: int, prune: bool):
        """merge_vis_under：合併事件時用本塊全部訓練相機投一次票。判成地下的顆粒：
        增生期（或 prune=False）回傳遮罩，呼叫端併進 dead_mask 交給 relocation（搬去表面；N 照舊＝SfM 分配的 cap，不扣 cap）；
        收割期（prune=True、增生已結束）直接刪（N 減少）。不動增生的母點機率。
        不扣 cap 的原因：v4 在 3000～6000 步每次判地下 20～33%（lab 11-09 b1／b3／b4），扣下去顆數就由地下判準決定、不是 SfM 分配（使用者 11-10）。"""
        vis = getattr(self, "_vis", None)
        if vis is None:
            if not getattr(self, "_mvu_warned", False):
                self._mvu_warned = True
                print("⚠⚠ [merge-vis] 沒有 SfM 視線一致性的深度格（找不到 points3D.bin 或相機對不到）=> 合併事件不刪地下顆粒", flush=True)
            return None
        relocate = (not prune) or global_step < int(getattr(self.config, "densify_until_iter", 0) or 0)
        if not relocate and not bool(getattr(self.config, "merge_vis_under_harvest", True)):
            if not getattr(self, "_mvu_harvest_off_said", False):
                self._mvu_harvest_off_said = True
                print(f"[merge-vis] step {global_step}：收割期不投票（merge_vis_under_harvest false；增生期累計搬 "
                      f"{int(getattr(self, '_mvu_moved', 0) or 0):,}）", flush=True)
            return None
        X = gaussian_model.gaussians["means"]
        n0 = X.shape[0]
        _t0 = time.time()
        self._vis_bmm = None
        floater, under, cv, iv = self._sfm_vis_classify(X, torch.arange(vis["R"].shape[0], device=X.device))
        am = self._anchor_mask(n0)
        if am is not None:
            under = under & ~am
        _gnd_note = ""
        if bool(getattr(self.config, "merge_vis_under_ground", False)):
            bmm = getattr(self, "_vis_bmm", None)
            if bmm is None:
                raise RuntimeError("merge_vis_under_ground：沒有局部地面格（sfm_vis_behind_max／_above_nn 沒設？）")
            n_hi = int((under & bmm).sum())
            under = under & ~bmm
            _gnd_note = f"｜只動貼地／地下（離地高的 {n_hi:,} 顆不動）"
        n_u = int(under.sum())
        if X.is_cuda:
            torch.cuda.synchronize()
        ms = (time.time() - _t0) * 1000
        out = None
        if n_u and not relocate:
            self._prune_reason = "地下刪掉"
            try:
                self._prune_points(under, gaussian_model, optimizers)
            finally:
                self._prune_reason = None
            _acc = getattr(self, "_absgrad_accum", None)
            if _acc is not None and _acc.shape[0] == n0:
                self._absgrad_accum = _acc[~under]
            self._max_radii2D = None
            self._max_tiles2D = None                                                     # N 變了，舊視窗長度對不上
        elif n_u:
            out = under
        k = "_mvu_moved" if relocate else "_mvu_cut"
        setattr(self, k, int(getattr(self, k, 0) or 0) + n_u)
        first = not getattr(self, "_mvu_announced", False)
        self._mvu_announced = True
        tail = (f"交給 relocation 搬去表面（N 不變；增生期累計搬 {int(getattr(self, '_mvu_moved', 0) or 0):,}）" if relocate
                else f"收割期直接刪 => N {n0:,} -> {gaussian_model.n_gaussians:,}（收割期累計刪 {int(getattr(self, '_mvu_cut', 0) or 0):,}）")
        print(f"[merge-vis] {'✅ 首次觸發' if first else '　'} step {global_step}：{vis['R'].shape[0]} 台相機投票 {ms:.0f} ms｜"
              f"地下（一直被擋）{n_u:,}／{n0:,}（{n_u / max(n0, 1):.2%}）、浮塊 {int(floater.sum()):,}（不動）、沒有 SfM 證據 {int((cv == 0).sum()):,}"
              + (f"｜地下票只算落後 {float(self.config.sfm_vis_behind_max):g}×容差內" if float(getattr(self.config, "sfm_vis_behind_max", 0.0) or 0.0) > 0 else "")
              + (f"（只套離地 > {float(vis.get('above', 0.0)):.4g} 的 {vis.get('bm_frac', 0.0):.1%} 顆）" if vis.get("gnd") is not None else "")
              + _gnd_note + f"｜{tail}", flush=True)
        return out

    @torch.no_grad()
    def _sfm_vis_probs(self, gaussian_model, probs, indices=None):
        c = self.config
        vis = getattr(self, "_vis", None)
        if not bool(getattr(c, "sfm_vis", False)) or vis is None:
            return probs
        step = int(getattr(self, "_ip_step", 0))
        hi = int(getattr(c, "sfm_birth_until_iter", -1) or -1)
        if step < int(getattr(c, "sfm_birth_from_iter", 0) or 0) or (hi > 0 and step > hi):
            return probs
        X = gaussian_model.gaussians["means"]
        if vis["step"] != step or vis.get("n") != X.shape[0]:      # 同一步的增生與搬家共用一次投票
            K = vis["R"].shape[0]; kk = int(getattr(c, "sfm_vis_cams", 32) or 0)
            pick = torch.arange(K, device=X.device) if kk <= 0 or kk >= K else torch.randperm(K, device=X.device)[:kk]   # <=0＝全部相機
            import time as _t
            _t0 = _t.time()
            if int(getattr(c, "sfm_vis_stream", 0) or 0) > 0:               # ★ 11-15 v5：用逐步累積的票，不重投全部相機
                floater, under, cv, iv = self._v5_classify(X)
                pick = torch.zeros(0, device=X.device)
            else:
                floater, under, cv, iv = self._sfm_vis_classify(X, pick)
            vis["bad"] = floater | under; vis["fl"] = floater; vis["un"] = under; vis["cv"] = cv
            self._sfm_under = under.to(torch.uint8)                    # ★ 11-09 熵閘門 vis_gate_need_under 讀（跟著 _PER_PARTICLE 剪／補）
            vis["step"] = step; vis["n"] = X.shape[0]; vis["ncam"] = int(pick.numel())
            if bool(getattr(c, "sfm_vis_noup", False)):
                self._sfm_noup_flag(X, cv, iv, step)
            if step // 1500 != getattr(self, "_sfm_vis_last", -1):
                torch.cuda.synchronize(); vis["ms"] = (_t.time() - _t0) * 1000
        bad = vis["bad"] if indices is None else vis["bad"][indices]
        if bad.shape[0] != probs.shape[0]:
            return probs
        eps = float(getattr(c, "sfm_vis_eps", 0.01))
        tot = probs.sum().clamp_min(1e-30)
        m0 = float(probs[bad].sum() / tot)
        _fac = getattr(self, "_v5_fac", None) if int(getattr(c, "sfm_vis_stream", 0) or 0) > 0 else None
        if _fac is not None and _fac.shape[0] == vis["bad"].shape[0]:
            out = probs * (_fac if indices is None else _fac[indices]).to(probs.dtype)     # （乙）軟化
        else:
            out = probs * torch.where(bad, torch.full_like(probs, eps), torch.ones_like(probs))
        m1 = float(out[bad].sum() / out.sum().clamp_min(1e-30))
        first = not getattr(self, "_sfm_vis_announced", False)
        if first or step // 1500 != getattr(self, "_sfm_vis_last", -1):
            self._sfm_vis_announced = True; self._sfm_vis_last = step // 1500
            n = vis["bad"].shape[0]
            print(f"[sfm-vis] {'✅ 首次觸發' if first else '　'} step {step}：{'搬家' if indices is not None else '增生'}抽母點｜"
                  f"浮塊（空區票）{int(vis['fl'].sum()):,}、地下（一直被擋）{int(vis['un'].sum()):,}、沒有 SfM 證據 {int((vis['cv'] == 0).sum()):,}／{n:,} 顆；"
                  f"機率質量 {m0:.1%} -> {m1:.1%}（× {eps:g}）｜" + (f"v5 逐步累積（事件判定 {vis.get('ms', 0):.0f} ms）" if int(getattr(c, "sfm_vis_stream", 0) or 0) > 0 else f"投票 {vis.get('ncam', 0)} 台相機、{vis.get('ms', 0):.0f} ms")
                  + (f"｜地下票只算落後 {float(c.sfm_vis_behind_max):g}×容差內" if float(getattr(c, "sfm_vis_behind_max", 0.0) or 0.0) > 0 else "")
                  + (f"（只套離地 > {float(vis.get('above', 0.0)):.4g} 的 {vis.get('bm_frac', 0.0):.1%} 顆）" if vis.get("gnd") is not None else "")
                  + (f"｜單側被擋＋證據稀不算地下 {vis['side_ex']:,}／{vis['side_un0']:,}" if "side_ex" in vis else ""), flush=True)
        return out

    # ────────── ★ 11-15 v5：逐步累積的浮塊票（sfm_vis_stream）
    def _v5_window(self, step: int) -> bool:
        c = self.config
        hi = int(getattr(c, "sfm_birth_until_iter", -1) or -1)
        # 抽母點（增生／搬家）只發生在增生期 => 增生期外投的票用不到（v4 也只在事件時投）
        return step >= int(getattr(c, "sfm_birth_from_iter", 0) or 0) and (hi <= 0 or step <= hi) and self._growing(step)

    @torch.no_grad()
    def _v5_vote(self, gaussian_model, batch, step: int) -> None:
        """這一步的訓練相機投一次空區票，逐顆累積（free：在觀測到的 SfM 點前面 > 容差；cover：落在有 SfM 的格）。"""
        c = self.config
        if bool(getattr(c, "sfm_vis_noup", False)):
            raise RuntimeError("sfm_vis_stream（v5）不能和 sfm_vis_noup 一起開（v5 不算「沒證據」）")
        k_every = int(getattr(c, "sfm_vis_stream", 0) or 0)
        if step % k_every != 0 or not self._v5_window(step):
            return
        vis = self._vis
        try:
            nm = batch[1][0]
        except Exception:
            nm = None
        k = vis["name2k"].get(nm) if isinstance(nm, str) else None
        if k is None:
            self._v5_miss = getattr(self, "_v5_miss", 0) + 1
            if self._v5_miss == 1:
                print(f"⚠⚠ [sfm-vis v5] step {step}：這台訓練相機（{nm!r}）不在 SfM 深度格的相機清單裡 => 這步不投票（之後同類情況只計數）", flush=True)
            return
        import time as _t
        X = gaussian_model.gaussians["means"].detach().float()
        N = X.shape[0]
        _timed = getattr(self, "_v5_n", 0) % 200 == 0                     # 取樣計時：前後都同步，才不會把排隊中的訓練工作算進來
        if _timed and X.is_cuda:
            torch.cuda.synchronize()
        _t0 = _t.time()
        t = getattr(self, "_v5_free", None)
        if t is None or t.shape[0] != N or getattr(self, "_v5_cov", None) is None or self._v5_cov.shape[0] != N:
            if t is not None:
                self._v5_reset = getattr(self, "_v5_reset", 0) + 1         # 長度對不上（不在已知的增減路徑）=> 歸零自癒
            self._v5_free = torch.zeros(N, device=X.device); self._v5_cov = torch.zeros(N, device=X.device)
        sl = slice(k, k + 1)
        f, b, cn, iv, cv = sfm_vis_votes(X, vis["R"][sl], vis["T"][sl], vis["fx"][sl], vis["fy"][sl], vis["cx"][sl], vis["cy"][sl],
                                         vis["W"][sl], vis["H"][sl], vis["dmin"][sl], vis["dmax"][sl], vis["cell"],
                                         float(getattr(c, "sfm_vis_px", 8.0)), return_cover_all=True)
        self._v5_free += f.float(); self._v5_cov += cv.float()
        self._v5_n = getattr(self, "_v5_n", 0) + 1
        if _timed and self._v5_n > 1:                                      # 第一次含暖機，不計
            if X.is_cuda:
                torch.cuda.synchronize()
            self._v5_ms = getattr(self, "_v5_ms", 0.0) + (_t.time() - _t0) * 1000
            self._v5_ms_n = getattr(self, "_v5_ms_n", 0) + 1
        if self._v5_n == 1:
            print(f"[sfm-vis v5] ✅ 首次觸發 step {step}：每 {k_every} 步用當前訓練相機投空區票、逐顆累積（相機 {nm}，第 {k} 台）｜"
                  f"這台：空區 {int(f.sum()):,}、有 SfM 證據 {int(cv.sum()):,}、視野內 {int(iv.sum()):,}／{N:,} 顆", flush=True)

    @torch.no_grad()
    def _v5_classify(self, X):
        """事件時：用累積票判浮塊（判準同 v4 的空區票），地下一律不判；判完累積乘 decay。回傳格式同 _sfm_vis_classify。"""
        c = self.config
        N = X.shape[0]
        fr, cv = getattr(self, "_v5_free", None), getattr(self, "_v5_cov", None)
        if fr is None or fr.shape[0] != N:
            fr = torch.zeros(N, device=X.device); cv = torch.zeros(N, device=X.device)
            self._v5_free, self._v5_cov = fr, cv
        floater = (fr >= float(getattr(c, "sfm_vis_free_min", 2))) & (fr >= float(getattr(c, "sfm_vis_free_frac", 0.0) or 0.0) * cv)
        under = torch.zeros_like(floater)
        _sk = float(getattr(c, "sfm_vis_stream_soft", 0.0) or 0.0)
        if _sk > 0:                                                          # （乙）軟化：x max((1 - phi)^k, eps)
            phi = torch.where(cv >= 2, fr / cv.clamp_min(1e-6), torch.zeros_like(fr)).clamp(0, 1)
            self._v5_fac = (1 - phi).pow(_sk).clamp_min(float(getattr(c, "sfm_vis_eps", 0.01)))
        else:
            self._v5_fac = None
        d = float(getattr(c, "sfm_vis_stream_decay", 0.5))
        ms = getattr(self, "_v5_ms", 0.0) / max(getattr(self, "_v5_ms_n", 0), 1)
        st = int(getattr(self, "_ip_step", 0))
        if st // 1500 != getattr(self, "_v5_last", -1):
            self._v5_last = st // 1500
            hv = cv > 0
            print(f"[sfm-vis v5] step {st}：累積 {getattr(self, '_v5_n', 0):,} 次投票（每次約 {ms:.1f} ms）｜判浮塊 {int(floater.sum()):,}／{N:,} 顆；"
                  f"有證據的顆粒 {int(hv.sum()):,}、證據數中位 {float(cv[hv].median()) if bool(hv.any()) else 0:.1f}"
                  + (f"｜⚠ 相機對不到 {self._v5_miss:,} 次" if getattr(self, "_v5_miss", 0) else "")
                  + (f"｜⚠ 長度不符歸零 {self._v5_reset} 次" if getattr(self, "_v5_reset", 0) else ""), flush=True)
        if d != 1.0:
            fr.mul_(d); cv.mul_(d)
        return floater, under, cv.round().long(), cv.round().long()

    @torch.no_grad()
    def _nocon_sink(self, gaussian_model, step: int) -> None:
        """★ 11-15 深夜：閘門出了新的「完全沒有幾何約束」判定 => 這些顆粒的高度上限往下降 sfm_nocon_sink_px 個像素長度。"""
        mr = getattr(self, "_metric_ref", None)
        m = mr() if mr is not None else None
        ds = getattr(m, "_depth_support", None) if m is not None else None
        if ds is None or getattr(ds, "nocon", None) is None or ds.nocon_ver == getattr(self, "_nocon_seen", 0):
            return
        self._nocon_seen = ds.nocon_ver
        X = gaussian_model.gaussians["means"]
        N = X.shape[0]
        nc = ds.nocon
        if nc.shape[0] > N:                                                   # 判定之後有剪枝 => 對不上，這次跳過
            self._nocon_skip = getattr(self, "_nocon_skip", 0) + 1
            return
        if nc.shape[0] < N:                                                   # 判定之後有增生（加在尾端）=> 新的不算
            nc = torch.cat([nc, torch.zeros(N - nc.shape[0], dtype=torch.bool, device=nc.device)])
        fl = getattr(self, "_pxf_log", None); kappa = float(getattr(self.config, "px_floor", 0.0) or 0.0)
        if fl is None or fl.shape[0] != N or kappa <= 0:
            if not getattr(self, "_nocon_pxwarn", False):
                self._nocon_pxwarn = True
                print(f"⚠⚠ [nocon-sink] step {step}：拿不到像素長度（px_floor 沒開或長度不符）=> 這次不沉", flush=True)
            return
        pxl = (torch.exp(fl) / kappa).nan_to_num(0.0, posinf=0.0).float()
        sel = nc & (pxl > 0)
        z = X[:, 2].detach().float()
        zmax = getattr(self, "_noup_z", None)
        if zmax is None or zmax.shape[0] != N:
            zmax = torch.full((N,), float("inf"), device=z.device)
        sk = float(self.config.sfm_nocon_sink_px)
        self._noup_z = torch.where(sel, torch.minimum(zmax, z) - sk * pxl, zmax)
        self._nocon_n = getattr(self, "_nocon_n", 0) + 1
        if self._nocon_n == 1 or self._nocon_n % 5 == 0:
            d = (sk * pxl[sel] * 100).median() if bool(sel.any()) else torch.tensor(0.0)
            print(f"[nocon-sink] {'✅ 首次觸發' if self._nocon_n == 1 else '　'} step {step}：完全沒有幾何約束 {int(nc.sum()):,}／{N:,} 顆，"
                  f"其中有像素長度的 {int(sel.sum()):,} 顆上限往下降 {sk:g} px（中位 {float(d):.1f} m）｜第 {self._nocon_n} 次"
                  + (f"｜長度對不上跳過 {self._nocon_skip} 次" if getattr(self, "_nocon_skip", 0) else ""), flush=True)

    @torch.no_grad()
    def sfm_free_cover(self, X, name):
        """★ 11-15（丙）metric 的深度支撐閘門呼叫：這台訓練相機（影像名）的 SfM 觀測格投票 => (free [N] bool, cover [N] bool)；拿不到回 None。"""
        vis = getattr(self, "_vis", None)
        if vis is None or not isinstance(name, str):
            return None
        k = vis["name2k"].get(name)
        if k is None:
            return None
        sl = slice(k, k + 1)
        f, b, cn, iv, cv = sfm_vis_votes(X.detach().float(), vis["R"][sl], vis["T"][sl], vis["fx"][sl], vis["fy"][sl], vis["cx"][sl], vis["cy"][sl],
                                         vis["W"][sl], vis["H"][sl], vis["dmin"][sl], vis["dmax"][sl], vis["cell"],
                                         float(getattr(self.config, "sfm_vis_px", 8.0)), return_cover_all=True)
        return f > 0, cv > 0

    def _v5_inherit(self, dst, par) -> None:
        """新增／搬家的顆粒繼承母點的累積票（它們就放在母點旁邊）。"""
        if dst.numel() == 0:
            return
        for key in ("_v5_free", "_v5_cov"):
            t = getattr(self, key, None)
            if t is None or t.shape[0] <= int(dst.max()):
                continue
            if par is not None and par.shape[0] == dst.shape[0]:
                t[dst] = t[par]
            else:
                t[dst] = 0

    @torch.no_grad()
    def _sfm_noup_flag(self, X, cv, iv, step: int) -> None:
        """sfm_vis_noup：投票後更新「沒證據」顆粒的高度上限（+inf＝不限制）。"""
        z = X[:, 2].detach()
        noev = (iv >= 3) & (cv == 0)
        zmax = getattr(self, "_noup_z", None)
        if zmax is None or zmax.shape[0] != z.shape[0]:
            zmax = torch.full_like(z, float("inf"), dtype=torch.float32)
        was = torch.isfinite(zmax)
        new = noev & ~was
        zmax = torch.where(new, z.float(), zmax)
        zmax = torch.where(noev, zmax, torch.full_like(zmax, float("inf")))     # 有了證據 => 解除
        _sk = float(getattr(self.config, "sfm_noup_sink_px", 0.0) or 0.0)
        if _sk > 0:                                                            # ★ 11-13 沒證據就往下沉：上限每次投票再降 _sk 像素長度
            fl = getattr(self, "_pxf_log", None); kappa = float(getattr(self.config, "px_floor", 0.0) or 0.0)
            if fl is not None and fl.shape[0] == z.shape[0] and kappa > 0:
                pxl = (torch.exp(fl) / kappa).nan_to_num(0.0, posinf=0.0).float()
                sink = noev
                _H = float(getattr(self.config, "sfm_noup_sink_min_h_px", 0.0) or 0.0)
                if _H > 0:                                                     # ★ 11-14 細物保護：只沉離下方 SfM 表面夠高的
                    zb = self._sfm_below_z(X)
                    if zb is not None:
                        sink = noev & ((z.float() - zb) > _H * pxl) & (pxl > 0)
                        if not getattr(self, "_sinkh_announced", False):
                            self._sinkh_announced = True
                            print(f"[sfm-noup-sink] ✅ 首次觸發 step {step}：細物保護 離下方 SfM 表面 > {_H:g} 像素長度才沉｜沒證據 {int(noev.sum()):,} 顆，"
                                  f"其中會沉 {int(sink.sum()):,}、只不准往上 {int((noev & ~sink).sum()):,}｜格子 {self._below['cell'] * 100:.2f} m", flush=True)
                zmax = torch.where(sink, torch.minimum(zmax, z.float()) - _sk * pxl, zmax)
                self._sink_n = int(sink.sum())
        self._noup_z = zmax
        first = not getattr(self, "_noup_announced", False)
        if first or step // 1500 != getattr(self, "_noup_last", -1):
            self._noup_announced = True; self._noup_last = step // 1500
            st = getattr(self, "_noup_stat", [0, 0, 0.0]); self._noup_stat = [0, 0, 0.0]
            print(f"[sfm-noup] {'✅ 首次觸發' if first else '　'} step {step}：沒證據（視野 >= 3 台、有 SfM 0 台）{int(noev.sum()):,}／{z.shape[0]:,} 顆"
                  f"｜新標 {int(new.sum()):,}、解除 {int((was & ~noev).sum()):,}｜上次報告以來：被往下夾 {st[1]:,} 顆次（{st[0]} 步）、"
                  f"平均每次夾掉 {100 * st[2] / max(st[1], 1):.2f} m"
                  + (f"｜新顆粒繼承上限 {getattr(self, '_noup_inh', 0):,} 顆" if bool(getattr(self.config, 'sfm_vis_noup_inherit', False)) else ""), flush=True)
            self._noup_inh = 0

    def _sfm_below_z(self, X):
        """★ 11-14 每顆正下方的 SfM 表面高度（見 config.sfm_noup_sink_min_h_px）；第一次呼叫時建格子。拿不到 SfM => None。"""
        b = getattr(self, "_below", None)
        if b is None:
            S = getattr(self, "_sfm_rel", None)
            if S is None or len(S) < 100:
                return None
            import numpy as np
            from scipy.spatial import cKDTree
            from scipy.ndimage import minimum_filter
            sub = S[np.random.default_rng(0).choice(len(S), min(len(S), 200_000), replace=False)]
            d, _ = cKDTree(sub).query(sub, k=2)
            cell = 8.0 * float(np.median(d[:, 1]))
            o0 = np.floor(S[:, :2].min(0) / cell).astype(np.int64) - 2
            ci = np.floor(S[:, :2] / cell).astype(np.int64) - o0
            shp = tuple(int(v) for v in ci.max(0) + 3)
            cid = ci[:, 0] * shp[1] + ci[:, 1]
            o = np.lexsort((S[:, 2], cid))
            u, f, c = np.unique(cid[o], return_index=True, return_counts=True)
            g = np.full(shp[0] * shp[1], np.inf)
            g[u] = S[o, 2][f + c // 10]                                  # 格內 10% 分位
            g = g.reshape(shp)
            for _ in range(256):                                         # 空格：由鄰格最小值往外補
                if np.isfinite(g).all():
                    break
                g = np.where(np.isfinite(g), g, minimum_filter(g, size=3))
            g = minimum_filter(g, size=3)                                # 3x3 鄰域最小＝下方表面的下包絡
            g[~np.isfinite(g)] = float(np.min(S[:, 2]))
            b = {"o0": torch.tensor(o0, device=X.device), "cell": cell, "shp": shp,
                 "g": torch.tensor(g, dtype=torch.float32, device=X.device), "zmin": float(np.min(S[:, 2]))}
            self._below = b
        ci = torch.floor(X[:, :2].detach().double() / b["cell"]).long() - b["o0"]
        ok = (ci[:, 0] >= 0) & (ci[:, 0] < b["shp"][0]) & (ci[:, 1] >= 0) & (ci[:, 1] < b["shp"][1])
        ci0 = ci[:, 0].clamp(0, b["shp"][0] - 1); ci1 = ci[:, 1].clamp(0, b["shp"][1] - 1)
        return torch.where(ok, b["g"][ci0, ci1], torch.full_like(b["g"][ci0, ci1], b["zmin"]))

    def _sfm_noup_clamp(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """每步結束（optimizer step 與 MCMC 雜訊之後）：沒證據的顆粒 z 夾在上限以下，上限只降不升。"""
        if float(getattr(self.config, "sfm_nocon_sink_px", 0.0) or 0.0) > 0:
            self._nocon_sink(gaussian_model, global_step)
        _k = int(getattr(self.config, "sfm_vis_noup_vote_every", 0) or 0)
        _ke = int(getattr(self.config, "sfm_noev_every", 0) or 0)
        if getattr(self, "_vis", None) is not None and (
                (_k > 0 and global_step < int(self.config.densify_from_iter) and (global_step == 1 or global_step % _k == 0))
                or (_ke > 0 and global_step % _ke == 0)):          # ★ 11-13 sfm_noev_every：任何階段都定期投票
            n = gaussian_model.n_gaussians                              # ★ 11-06 noup v2：增生開始前也投票標記（第 1 步起）
            self._sfm_vis_probs(gaussian_model, torch.ones(n, device=gaussian_model.gaussians["means"].device), None)
        zmax = getattr(self, "_noup_z", None)
        if zmax is None:
            return
        m = gaussian_model.gaussians["means"]
        if zmax.shape[0] != m.shape[0]:
            return
        with torch.no_grad():
            sel = torch.nonzero(torch.isfinite(zmax), as_tuple=True)[0]
            if sel.numel() == 0:
                return
            z = m[sel, 2].float(); lim = zmax[sel]
            over = z > lim
            nz = torch.minimum(z, lim)
            m[sel, 2] = nz.to(m.dtype)
            zmax[sel] = nz
            st = getattr(self, "_noup_stat", [0, 0, 0.0])
            n_over = int(over.sum())
            st[0] += 1; st[1] += n_over; st[2] += float((z - lim)[over].sum()) if n_over else 0.0
            self._noup_stat = st

    @staticmethod
    def _px_floor_log(means, cams, res: float, kappa: float, chunk: int = 8192):
        """每顆粒：看得到它（投影在畫面內、在相機前方）的訓練相機裡最小的 深度/fx => log(kappa x 那個值)；沒有相機看得到 => -inf（不夾）。"""
        dev = means.device
        W2C = cams.world_to_camera.to(dev).float()                                   # [K,4,4] 轉置過：p_cam = [p,1] @ W2C
        fx = cams.fx.to(dev).float(); fy = cams.fy.to(dev).float(); cx = cams.cx.to(dev).float(); cy = cams.cy.to(dev).float()
        Wd = cams.width.to(dev).float(); Hd = cams.height.to(dev).float()
        out = torch.empty(means.shape[0], device=dev)
        for i in range(0, means.shape[0], chunk):
            X = means[i:i + chunk].float()
            pc = torch.einsum("nj,kjl->nkl", X, W2C[:, :3, :3]) + W2C[:, 3, :3][None]  # [n,K,3]
            z = pc[..., 2]
            zc = z.clamp_min(1e-6)
            u = fx[None] * pc[..., 0] / zc + cx[None]; v = fy[None] * pc[..., 1] / zc + cy[None]
            vis = (z > 1e-6) & (u >= 0) & (u < Wd[None]) & (v >= 0) & (v < Hd[None])
            q = torch.where(vis, z / fx[None], torch.full_like(z, float("inf"))).min(1).values
            out[i:i + chunk] = torch.where(torch.isfinite(q), torch.log(kappa * q / max(res, 1e-6)), torch.full_like(q, float("-inf")))
        return out

    @staticmethod
    def _px_floor_log_linear(means, cams, res: float, kappa: float, chunk: int = 8192):
        """★ 11-21 與 _px_floor_log 同義（見 config.pxf_linear）：可見性與 z/fx 都是 (X,1) 的線性函數 => 一次 GEMM＋比較。"""
        dev = means.device
        W2C = cams.world_to_camera.to(dev).float()
        fx = cams.fx.to(dev).float(); fy = cams.fy.to(dev).float(); cx = cams.cx.to(dev).float(); cy = cams.cy.to(dev).float()
        Wd = cams.width.to(dev).float(); Hd = cams.height.to(dev).float()
        K = W2C.shape[0]
        Mx = W2C[:, :, 0]; My = W2C[:, :, 1]; Mz = W2C[:, :, 2]      # [K,4]：對 (X,1) 的相機座標係數（p_cam = [p,1] @ W2C）
        Lu = fx[:, None] * Mx + cx[:, None] * Mz                     # u·z
        Lv = fy[:, None] * My + cy[:, None] * Mz                     # v·z
        A = torch.cat([Mz / fx[:, None], Lu, Wd[:, None] * Mz - Lu, Lv, Hd[:, None] * Mz - Lv], 0).T.contiguous()   # [4, 5K]
        zmin = (1e-6 / fx)[None]
        out = torch.empty(means.shape[0], device=dev)
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for i in range(0, means.shape[0], chunk):
                X = means[i:i + chunk].float()
                P = torch.cat([X, torch.ones_like(X[:, :1])], 1) @ A
                z, u, uw, v, vh = P.split(K, 1)
                vis = (z > zmin) & (u >= 0) & (uw > 0) & (v >= 0) & (vh > 0)
                q = torch.where(vis, z, torch.full_like(z, float("inf"))).min(1).values
                out[i:i + chunk] = torch.where(torch.isfinite(q), torch.log(kappa * q / max(res, 1e-6)), torch.full_like(q, float("-inf")))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        return out

    def _px_floor_clamp(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """每步結束：尺度夾在「最近可見相機裡 px_floor 像素」以上（點精靈吸收態的修法；見 config.px_floor）。"""
        kappa = float(self.config.px_floor)
        s = gaussian_model.gaussians["scales"]; m = gaussian_model.gaussians["means"]
        res = float(getattr(pl_module, "_res_now", 1.0) or 1.0)
        fl = getattr(self, "_pxf_log", None)
        k = max(1, int(getattr(self.config, "px_floor_interval", 50) or 50))
        with torch.no_grad():
            _lin = bool(getattr(self.config, "pxf_linear", False))
            _r0 = getattr(self, "_pxf_res", None)
            if _lin and fl is not None and fl.shape[0] == m.shape[0] and global_step % k != 0 and _r0 is not None and res != _r0:
                # ★ 11-21 pxf_linear ②：fl = log(kappa q / res) => 解析度改變只平移（精確；-inf 照舊）
                fl = fl + (math.log(max(_r0, 1e-6)) - math.log(max(res, 1e-6)))
                self._pxf_log = fl; self._pxf_res = res
                print(f"[px-floor] step {global_step}：解析度 x{_r0:g} -> x{res:g}，下限平移 {math.log(max(_r0, 1e-6)) - math.log(max(res, 1e-6)):+.4f}（log），不重投影", flush=True)
            if fl is None or fl.shape[0] != m.shape[0] or global_step % k == 0 or res != getattr(self, "_pxf_res", None):
                import time
                _t0 = time.perf_counter()
                _fn = self._px_floor_log_linear if _lin else self._px_floor_log
                fl = _fn(m, pl_module.trainer.datamodule.dataparser_outputs.train_set.cameras, res, kappa)
                if not getattr(self, "_pxf_announced", False) and m.is_cuda:
                    torch.cuda.synchronize()
                self._pxf_ms = (time.perf_counter() - _t0) * 1e3
                self._pxf_log = fl; self._pxf_res = res
            lo = fl[:, None].to(s.dtype)
            low = s.max(1).values < fl.to(s.dtype)                  # 長軸不到下限（兩軸都在濾波以下＝吸收態）
            n_low = int(low.sum())
            _mode = str(getattr(self.config, "px_floor_mode", "inflate") or "inflate")
            if _mode != "inflate" and not (bool(getattr(self.config, "px_sprite_full_res_only", False)) and res < 1.0):
                self._px_sprite_event(low, n_low, gaussian_model, global_step, pl_module, _mode)   # ★ 11-14 刪除／吸收臂：不撐，定期處理
                return
            if n_low:
                s.copy_(torch.where(low[:, None], torch.maximum(s, lo), s))
            st = getattr(self, "_pxf_stat", [0, 0])
            st[0] += 1; st[1] += n_low; self._pxf_stat = st
            if not getattr(self, "_pxf_announced", False) or global_step % 1500 == 0:
                fin = torch.isfinite(fl)
                qs = torch.quantile(torch.exp(fl[fin][:1_000_000]).float(), torch.tensor([.1, .5, .9], device=fl.device)).tolist() if fin.any() else [float("nan")] * 3
                print(f"[px-floor] {'✅ 首次觸發 ' if not getattr(self, '_pxf_announced', False) else ''}step {global_step}：下限 {kappa:g} px x 最近可見深度/fx"
                      f"（訓練解析度 x{res:g}）｜本步被拉回 {n_low:,}／{m.shape[0]:,} 顆｜下限 q10/50/90 {qs[0]*100:.2f}/{qs[1]*100:.2f}/{qs[2]*100:.2f} m"
                      f"｜沒有相機看得到（不夾）{int((~fin).sum()):,}｜近 {st[0]} 步平均每步拉回 {st[1] / max(st[0], 1):,.0f} 顆"
                      f"｜重算下限 {getattr(self, '_pxf_ms', float('nan')):.0f} ms（每 {k} 步）", flush=True)
                self._pxf_announced = True; self._pxf_stat = [0, 0]

    def _px_sprite_event(self, low, n_low: int, gaussian_model, global_step: int, pl_module, mode: str) -> None:
        """★ 11-14 點精靈刪除／吸收（config.px_floor_mode）。增生期判死＝opacity 壓到 sigmoid(-30)（MCMC 每次增生事件搬走 o <= min_opacity 的），
        收割期直接刪（_prune_points；N 變了 px_floor 快取下一步自動重算）。"""
        k = max(1, int(getattr(self.config, "px_sprite_interval", 500) or 500))
        if global_step < int(self.config.densify_from_iter) or global_step % k != 0 or n_low == 0:
            return
        opt = getattr(pl_module, "gaussian_optimizers", None)
        n0 = int(low.shape[0]); n_abs = 0; info = {}
        if mode == "absorb":
            from .merge_ops import absorb_step
            _I, _J, info = absorb_step(gaussian_model, low, color_tol=0.1, min_opacity_src=0.0,   # 顏色門檻同 trim_merge_first
                                       chunk=1 << 16)   # ★ 11-15 本機 6 GB：預設 1<<19 一批的鄰域 PCA（批次 eigh）要配 2 GB => OOM；分小批結果相同
            n_abs = int(_J.numel())
            if _I.numel() > 0 and opt is not None:
                self.replace_tensors_to_optimizers(gaussian_model, opt, inds=_I)          # 吸收者 Adam 重設（同 trim_merge_first）
        grow = self._growing(global_step)
        if grow or opt is None:
            raw_o = gaussian_model.gaussians["opacities"]
            raw_o[low] = -30.0
            how = "判死（o≈0，等增生事件搬走）"
        else:
            self._prune_reason = f"點精靈{'吸收' if mode == 'absorb' else '刪除'}"
            try:
                self._prune_points(low, gaussian_model, opt)
            finally:
                self._prune_reason = None
            self._max_radii2D = None
            self._max_tiles2D = None
            how = f"直接刪（N {n0:,} -> {gaussian_model.n_gaussians:,}）"
        tot = getattr(self, "_pxs_total", [0, 0]); tot[0] += n_low; tot[1] += n_abs; self._pxs_total = tot
        first = not getattr(self, "_pxs_announced", False)
        if first or global_step % 1500 == 0:
            self._pxs_announced = True
            print(f"[px-sprite] {'✅ 首次觸發 ' if first else ''}step {global_step}（{mode}）：點精靈 {n_low:,}／{n0:,} 顆"
                  + (f"，其中 {n_abs:,} 顆先併進同平面鄰居（立面 {100 * info.get('facade', 0):.0f}%）" if mode == "absorb" else "")
                  + f"｜{how}｜累計處理 {tot[0]:,}、吸收 {tot[1]:,}", flush=True)

    def _harvest_prune_dead(self, gaussian_model, optimizers, global_step: int) -> int:
        """增生後刪 MCMC 判死的顆粒（config.harvest_prune_dead）。回傳刪掉的顆數。"""
        k = max(1, int(getattr(self.config, "harvest_prune_dead_interval", 500) or 500))
        if global_step % k != 0:
            return 0
        with torch.no_grad():
            dead = (gaussian_model.get_opacities() <= self._current_min_opacity(global_step)).reshape(-1)
            _sf = self._sea_floater_mask(gaussian_model, global_step)
            if _sf is not None:
                dead = dead | _sf                                 # ★ 11-17 規格 6 v2 B：增生後海面上方的孤立浮塊直接刪
            n_d = int(dead.sum()); n0 = int(dead.shape[0])
            if n_d > 0:
                self._prune_points(dead, gaussian_model, optimizers)
        tot = getattr(self, "_hpd_total", 0) + n_d; self._hpd_total = tot
        if not getattr(self, "_hpd_announced", False) or global_step % 3000 == 0:
            print(f"[harvest-prune-dead] {'✅ 首次觸發 ' if not getattr(self, '_hpd_announced', False) else ''}step {global_step}："
                  f"o <= {self._current_min_opacity(global_step):g} 的死顆粒刪 {n_d:,}／{n0:,}（增生後累計 {tot:,}）", flush=True)
            self._hpd_announced = True
        return n_d

    def _merge_vc_prio(self, gaussian_model, n0: int, global_step: int):
        """★ 2026-11-27 merge_prio_vc：逐顆 prio＝(V/C)／中位數夾到 [0.25, 4]（越低越先併）；拿不到 V/C => None（照原本排序）。"""
        st = getattr(gaussian_model, "_trim_state", None) or {}
        mv = int(getattr(self.config, "vpc_min_views", 100))
        for kv, kc, kn, tag in (("V", "C", "views", "當前窗口"), ("Vprev", "Cprev", "views_prev", "上一個窗口")):
            V, C, nv = st.get(kv), st.get(kc), int(st.get(kn, 0) or 0)
            if V is None or C is None or nv < mv or V.shape[0] > n0 or C.shape[0] > n0:
                continue
            V, C = V.float(), C.float()
            if V.shape[0] < n0:                                    # 之後才生的顆粒：C＝0 => 中性
                V = torch.cat([V, V.new_zeros(n0 - V.shape[0])]); C = torch.cat([C, C.new_zeros(n0 - C.shape[0])])
            seen = C > 0
            if not bool(seen.any()):
                continue
            vc = V[seen] / C[seen]
            med = vc.median().clamp_min(1e-12)
            prio = torch.ones(n0, device=V.device)
            prio[seen] = (vc / med).clamp(0.25, 4.0)
            if not getattr(self, "_mvc_announced", False) or global_step % 4500 == 0:
                q = torch.quantile(prio[seen][:1_000_000], torch.tensor([0.1, 0.5, 0.9], device=prio.device)).tolist()
                print(f"[merge-prio-vc] {'✅ 首次觸發 ' if not getattr(self, '_mvc_announced', False) else '　'}step {global_step}：用{tag}（{nv} 視角）、"
                      f"有被看到 {int(seen.sum()):,}／{n0:,}；prio p10/p50/p90 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}（低＝先併）", flush=True)
                self._mvc_announced = True
            return prio
        if not getattr(self, "_mvc_warned", False):
            self._mvc_warned = True
            print("⚠⚠ [merge-prio-vc] 拿不到夠長的 V/C 窗口（trim_running_vc 沒開，或兩個窗口都不足 vpc_min_views）=> 這次照原本排序", flush=True)
        return None

    def _merge_exclude(self, gaussian_model, n0: int):
        """合併排除：錨點（sfm_lock）＋ trim_hidden 判為被擋的（這個窗口在畫面內、覆蓋 0 => 該剪不該併；11-07 使用者「合併加相關判定」）。"""
        ex = self._anchor_mask(n0)
        st = getattr(gaussian_model, "_trim_state", None)
        if st and "F" in st and "C" in st and st["F"].shape[0] == n0 and st["C"].shape[0] == n0:
            hid = (st["F"] > 0) & (st["C"] == 0)
            n_h = int(hid.sum())
            if n_h:
                ex = hid if ex is None else (ex | hid)
                if not getattr(self, "_mx_announced", False):
                    self._mx_announced = True
                    print(f"[merge-hidden] ✅ 首次觸發：合併排除被擋的 {n_h:,} 顆（畫面內、覆蓋 0）", flush=True)
        return ex

    def _sfm_birth_probs(self, gaussian_model, probs, indices=None):
        c = self.config
        r = float(getattr(c, "sfm_birth_radius", 0.0) or 0.0)
        if r <= 0 or getattr(self, "_sfm_grid", None) is None:
            return probs
        step = int(getattr(self, "_ip_step", 0))
        hi = int(getattr(c, "sfm_birth_until_iter", -1) or -1)
        if step < int(getattr(c, "sfm_birth_from_iter", 0) or 0) or (hi > 0 and step > hi):
            return probs
        X = gaussian_model.gaussians["means"]
        X = X if indices is None else X[indices]
        if X.shape[0] != probs.shape[0]:
            return probs
        far = self._sfm_dist(X) > r
        eps = float(getattr(c, "sfm_birth_eps", 0.01))
        tot = probs.sum().clamp_min(1e-30)
        m0 = float(probs[far].sum() / tot)
        out = probs * torch.where(far, torch.full_like(probs, eps), torch.ones_like(probs))
        m1 = float(out[far].sum() / out.sum().clamp_min(1e-30))
        first = not getattr(self, "_sfm_birth_announced", False)
        if first or step // 1500 != getattr(self, "_sfm_birth_last", -1):
            self._sfm_birth_announced = True; self._sfm_birth_last = step // 1500
            print(f"[sfm-birth] {'✅ 首次觸發' if first else '　'} step {step}：{'搬家' if indices is not None else '增生'}抽母點，"
                  f"離 SfM > {r * 100:.1f} m 的 {int(far.sum()):,}／{X.shape[0]:,} 顆；機率質量 {m0:.1%} -> {m1:.1%}（× {eps:g}）", flush=True)
        return out

    def _sfm_report(self, gaussian_model, step: int) -> None:
        iv = int(getattr(self.config, "sfm_report_interval", 1500) or 0)
        if iv <= 0 or step % iv != 0 or getattr(self, "_sfm_grid", None) is None:
            return
        with torch.no_grad():
            o = gaussian_model.get_opacities().reshape(-1)
            r = float(getattr(self.config, "sfm_birth_radius", 0.0) or 0.0) or 0.05
            op = o > 0.5
            d = self._sfm_dist(gaussian_model.gaussians["means"][op])
            s = (f"[sfm] step {step}：N {o.shape[0]:,}；不透明 {int(op.sum()):,}，其中離 SfM > {r * 100:.1f} m {int((d > r).sum()):,}"
                 f"（{float((d > r).float().mean()):.1%}）、> 10 m {int((d > 0.1).sum()):,}")
            am = self._anchor_all(o.shape[0])
            if am is not None:
                sel = torch.nonzero(am, as_tuple=True)[0]
                mv = (gaussian_model.gaussians["means"][sel].float() - self._anchor_xyz[self._anchor[sel]].float()).norm(dim=-1) * 100
                n0 = int(self._anchor_xyz.shape[0])
                s += (f"；錨點 {sel.numel():,}／{n0:,}（不透明 {int((am & op).sum()):,}、近乎透明 o<0.05 {int((am & (o < 0.05)).sum()):,}"
                      + (f"；位移中位 {float(mv.median()):.2f} m、>1 m {float((mv > 1).float().mean()):.1%}、>5 m {float((mv > 5).float().mean()):.1%}" if sel.numel() else "")
                      + "）")
                f = getattr(self, "_anchor_fates", None)
                if f:
                    s += "；累計離開：" + "、".join(f"{k} {v:,}" for k, v in f.items())
        print(s, flush=True)

    def relocate_gs(self, gaussian_model, optimizers, dead_mask) -> None:
        dead_mask = self._anchor_exclude(dead_mask, gaussian_model)
        self._anchor_fate(dead_mask, "搬家")                          # 追蹤模式才會有（鎖定模式錨點已被排除）
        # ★ 12-05 晚 trim_unseen 真正的 bug：父類 relocate 把 `_trim_state` 每個鍵的「搬家的」與「宿主」槽位都歸零（V／C 該這樣），
        #   U 也被歸零 => 宿主（活著、被看到的、依 o 抽 => 多半 o > 0.5）在同一步的 unseen 檢查被當成「整個窗口沒被看到」刪掉。
        #   3000／6000／9000 步（大批搬家＋unseen 檢查同一步）刪掉的顆數＝搬家比例 x N（1.4% x 1.33M ≈ 1.8 萬），Morton 補 1 修不到。
        #   => 先存 U，父類做完後整條還原（宿主保留原本的計數），搬家的設 1（剛出生，下一個窗口才判）。
        _st = getattr(gaussian_model, "_trim_state", None)
        _u0 = _st["U"].clone() if (_st is not None and "U" in _st and _st["U"].shape[0] == dead_mask.shape[0]) else None
        super().relocate_gs(gaussian_model, optimizers, dead_mask)
        for k in ("_occ_n", "_see_n", "_sfm_under"):                   # 搬家的＝新位置 => 遮擋計數重來、地下票作廢（等下次投票）
            t = getattr(self, k, None)
            if t is not None and t.shape[0] == dead_mask.shape[0]:
                t[dead_mask] = 0
        if _u0 is not None and "U" in _st and _st["U"].shape[0] == _u0.shape[0]:
            _u0[dead_mask] = 1.0
            _st["U"] = _u0
        if getattr(self, "_v5_free", None) is not None and self._v5_free.shape[0] == dead_mask.shape[0] and bool(dead_mask.any()):
            self._v5_inherit(dead_mask.nonzero(as_tuple=True)[0], getattr(self, "_last_parent_idx", None))   # ★ 11-15 v5
        t = getattr(self, "_pxf_log", None); par = getattr(self, "_last_parent_idx", None)   # px_floor：搬家的＝母點旁邊 => 繼承母點的下限
        if t is not None and t.shape[0] == dead_mask.shape[0]:
            di = dead_mask.nonzero(as_tuple=True)[0]
            if par is not None and par.shape[0] == di.shape[0]:
                t[di] = t[par]
            else:
                self._pxf_log = None                                    # 對不上 => 下一步全量重算
        t = getattr(self, "_noup_z", None)                             # 搬家的＝新位置 => 高度上限解除，等下次投票（v2：繼承母點的）
        if t is not None and t.shape[0] == dead_mask.shape[0]:
            di = dead_mask.nonzero(as_tuple=True)[0]
            par = getattr(self, "_last_parent_idx", None)
            if bool(getattr(self.config, "sfm_vis_noup_inherit", False)) and par is not None and par.shape[0] == di.shape[0]:
                t[di] = t[par]
                self._noup_inh = getattr(self, "_noup_inh", 0) + int(torch.isfinite(t[di]).sum())
            else:
                t[dead_mask] = float("inf")
        if (self._inplane_on() or self._price_on() or getattr(self, "_sfmn", None) is not None) and bool(dead_mask.any()):
            with torch.no_grad():
                self._inplane_birth(gaussian_model, dead_mask.nonzero(as_tuple=True)[0])   # 搬家的＝新點（宿主留在原地）
        if getattr(self, "_r2_surf", None) is not None and bool(dead_mask.any()):
            with torch.no_grad():
                self._r2_birth(gaussian_model, dead_mask.nonzero(as_tuple=True)[0])

    def add_new_gs(self, gaussian_model, optimizers):
        n0 = gaussian_model.n_gaussians
        if self._price_on() and getattr(self, "_price_cap", None) is None:
            _ci = int(getattr(self.config, "price_cap_init", 0) or 0)       # 價格接手前的容量（訓練中合併已扣的照扣）
            if _ci > 0:
                self._cap_cut = max(int(getattr(self, "_cap_cut", 0) or 0), int(self.config.cap_max) - _ci)
        out = super().add_new_gs(gaussian_model, optimizers)
        n1 = gaussian_model.n_gaussians
        if n1 > n0:
            self._per_particle_extend(n0, n1)
            self._vlast_extend(gaussian_model, n0, n1)
            if getattr(self, "_v5_free", None) is not None and self._v5_free.shape[0] == n1:
                self._v5_inherit(torch.arange(n0, n1, device=self._v5_free.device), getattr(self, "_last_parent_idx", None))   # ★ 11-15 v5
            t = getattr(self, "_pxf_log", None); par = getattr(self, "_last_parent_idx", None)
            if t is not None and t.shape[0] == n1:
                if par is not None and par.shape[0] == n1 - n0:
                    t[n0:n1] = t[par]                                     # px_floor：新增的繼承母點的下限（11-07 v2）
                else:
                    self._pxf_log = None
            t = getattr(self, "_noup_z", None); par = getattr(self, "_last_parent_idx", None)
            if bool(getattr(self.config, "sfm_vis_noup_inherit", False)) and t is not None and par is not None \
                    and t.shape[0] == n1 and par.shape[0] == n1 - n0:
                t[n0:n1] = t[par]                                         # ★ 11-06 新增的繼承母點的高度上限（noup v2）
                self._noup_inh = getattr(self, "_noup_inh", 0) + int(torch.isfinite(t[n0:n1]).sum())
        if (self._inplane_on() or self._price_on() or getattr(self, "_sfmn", None) is not None) and n1 > n0:
            with torch.no_grad():
                self._inplane_birth(gaussian_model, torch.arange(n0, n1, device=gaussian_model.gaussians["means"].device))
        if getattr(self, "_r2_surf", None) is not None and n1 > n0:
            with torch.no_grad():
                self._r2_birth(gaussian_model, torch.arange(n0, n1, device=gaussian_model.gaussians["means"].device))
        return out

    # ────────── 遮擋回收（occl_*）
    def _occl_step(self, gaussian_model, outputs, batch, dead_mask, global_step: int):
        c = self.config
        a, z = outputs.get("rend_alpha"), outputs.get("surf_depth")
        if a is None or z is None:
            if not getattr(self, "_oc_warned", False):
                self._oc_warned = True
                print(f"⚠⚠ [occl] step {global_step}：拿不到完整路徑的 rend_alpha／surf_depth => 不判（之後不再提醒）", flush=True)
            return dead_mask
        a = a.reshape(a.shape[-2:]).detach(); z = z.reshape(z.shape[-2:]).detach()
        H, W = a.shape
        cam = batch[0]
        N = gaussian_model.n_gaussians
        dev = a.device
        for k in ("_occ_n", "_see_n"):
            t = getattr(self, k, None)
            if t is None or t.shape[0] != N:
                setattr(self, k, torch.zeros(N, device=dev))
        with torch.no_grad():
            X = gaussian_model.gaussians["means"].detach().float()
            p = torch.cat([X, torch.ones_like(X[:, :1])], 1) @ cam.world_to_camera.float()
            zc = p[:, 2]
            u = float(cam.fx) * p[:, 0] / zc.clamp_min(1e-6) + float(cam.cx)
            v = float(cam.fy) * p[:, 1] / zc.clamp_min(1e-6) + float(cam.cy)
            ui = (u * (W / float(cam.width))).floor().long(); vi = (v * (H / float(cam.height))).floor().long()
            ok = (zc > 0.2) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
            zs, aa = z[vi, ui], a[vi, ui]
            occ = ok & (zs > 0) & (aa > 0.95) & (zc > zs * (1.0 + float(c.occl_margin)))
            self._occ_n += occ.float()
            self._see_n += (ok & ~occ).float()
            rec = (self._occ_n >= int(c.occl_recycle_min)) & (self._see_n == 0)
            n_rec = int(rec.sum())
            if n_rec:
                self._occ_n[rec] = 0
            out = dead_mask | rec
        if not getattr(self, "_oc_announced", False) or global_step % 2000 == 0:
            print(f"[occl] {'✅ 首次觸發' if not getattr(self, '_oc_announced', False) else '　'} step {global_step}：這個視角被擋 {int(occ.sum()):,}／看得到 {int((ok & ~occ).sum()):,}；"
                  f"累計被擋 >= {int(c.occl_recycle_min)} 且從沒看得到 => 回收 {n_rec:,} 顆（N {N:,}）", flush=True)
            self._oc_announced = True
        return out

    # ────────── MCMC 補洞放點（hole_fill_*）
    def demand_map_step(self, step: int) -> bool:
        """★ 11-11 規格 2 §2：這一步（training_step 的 global_step）是不是「需求地圖補貨」的補洞事件步 => metric 要交出上限圖。
        規則與 renderer 強制完整路徑的那條相同（補洞事件＝densification_interval 的倍數、hole_fill_from_iter <= step < densify_until_iter）。"""
        c = self.config
        if not bool(getattr(c, "hole_fill_demand", False)) or float(getattr(c, "hole_fill_frac", 0.0) or 0.0) <= 0:
            return False
        return (step % int(getattr(c, "densification_interval", 100) or 100) == 0
                and step >= int(getattr(c, "hole_fill_from_iter", 1000) or 0) and step < int(getattr(c, "densify_until_iter", 0) or 0))

    def _hole_fill(self, gaussian_model, optimizers, outputs, batch, pl_module, dead_mask, global_step: int):
        c = self.config
        a, z = outputs.get("rend_alpha"), outputs.get("surf_depth")
        m = getattr(getattr(pl_module, "metric", None), "_bm_cur", None)
        inv = batch[2] if len(batch) > 2 else None
        if isinstance(inv, (tuple, list)):
            inv = inv[0]
        cam = batch[0]
        why = ("完整路徑的 rend_alpha／surf_depth" if a is None or z is None else "塊外遮罩（metric.block_mask_dir）" if m is None
               else "單目深度" if inv is None else "")
        if why:
            if not getattr(self, "_hf_warned", False):
                self._hf_warned = True
                print(f"⚠⚠ [hole-fill] step {global_step}：拿不到{why} => 這次不補（之後不再提醒）", flush=True)
            return dead_mask
        a = a.reshape(a.shape[-2:]).detach(); z = z.reshape(z.shape[-2:]).detach()
        H, W = a.shape
        if int(cam.width) != W or int(cam.height) != H:
            if not getattr(self, "_hf_size_warned", False):
                self._hf_size_warned = True
                print(f"⚠⚠ [hole-fill] 渲染 {W}x{H} ≠ 相機 {int(cam.width)}x{int(cam.height)}（條帶？）=> 不補", flush=True)
            return dead_mask
        dev = a.device
        def fit(x):
            x = x.reshape(x.shape[-2:]).to(dev).float()
            return x if x.shape == (H, W) else torch.nn.functional.interpolate(x[None, None], size=(H, W), mode="nearest")[0, 0]
        inv = fit(inv); A = fit(m) == 1
        holes, deeper = hole_candidates(a, z, inv, A, float(c.hole_fill_margin))
        dem = bool(getattr(c, "hole_fill_demand", False))
        pw = None                                                             # 需求地圖：候選像素的抽樣權重（None＝原本的均勻抽）
        Wm = None
        if dem:
            Wm = outputs.get("rend_capw")
            if Wm is None:
                if not getattr(self, "_hfd_warned", False):
                    self._hfd_warned = True
                    print(f"⚠⚠ [hole-fill-demand] step {global_step}：拿不到落後權重 W（rend_capw；這一步沒有上限圖？光柵器沒重編？）"
                          f"=> 只補 α<0.5 的洞（之後不再提醒）", flush=True)
                wt = holes.float()
            else:
                Wm = fit(Wm.detach())
                wt = torch.where(A & (inv > 1e-6), Wm.clamp_min(0.0), torch.zeros_like(Wm)) + holes.float()
            wt = wt.reshape(-1)
            pix = torch.nonzero(wt > 0, as_tuple=True)[0]
            pw = wt[pix]
        else:
            pix = torch.nonzero((holes | deeper).reshape(-1), as_tuple=True)[0]
        N = gaussian_model.n_gaussians
        K = min(int(pix.numel()), int(float(c.hole_fill_frac) * N))
        if K <= 0:
            if dem:
                self._hfd_report(global_step, pl_module, Wm, holes, 0)
            return dead_mask
        o = gaussian_model.get_opacities().reshape(-1)
        slots = dead_mask.nonzero(as_tuple=True)[0]
        n_dead = int(slots.numel())
        if n_dead < K:
            _am = self._anchor_mask(o.shape[0])
            low = torch.nonzero((~dead_mask) & (o < 0.05) & (~_am if _am is not None else True), as_tuple=True)[0]
            low = low[torch.argsort(o[low])][: K - n_dead]
            slots = torch.cat([slots, low])
        else:
            slots = slots[torch.randperm(n_dead, device=dev)[:K]]
        K = int(slots.numel())
        if K == 0:
            return dead_mask
        if getattr(self, "_anchor", None) is not None:                    # 追蹤模式：被拿去補洞的錨點記帳
            _sm = torch.zeros(o.shape[0], dtype=torch.bool, device=dev); _sm[slots] = True
            self._anchor_fate(_sm, "補洞")
        if pw is None:
            pix = pix[torch.randperm(pix.numel(), device=dev)[:K]]
        else:
            pix = pix[torch.multinomial(pw, K, replacement=False)]           # 缺越多抽越多
        rows, cols = pix // W, pix % W
        zm = 1.0 / inv.clamp_min(1e-6)
        fx, fy, cx, cy = (float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy))
        w2c = cam.world_to_camera.float()
        zk = zm[rows, cols]
        P = backproject(cols.float() + 0.5, rows.float() + 0.5, zk, fx, fy, cx, cy, w2c)
        Rn = frame_from_normal(mono_normals(zm, rows, cols, fx, fy, cx, cy, w2c, cam.camera_center.float()))
        from .merge_ops import _mat2q, _C0
        gt = batch[1][1]
        gt = (gt if gt.is_floating_point() else gt.float() / 255.0).to(dev)
        if tuple(gt.shape[-2:]) != (H, W):
            gt = torch.nn.functional.interpolate(gt[None].float(), size=(H, W), mode="bilinear", align_corners=False)[0]
        rgb = gt[:3, rows, cols].T.clamp(0, 1)                                    # [K, 3]
        s = (float(c.hole_fill_scale_px) * zk / fx).clamp_min(1e-6)
        g = gaussian_model.gaussians
        with torch.no_grad():
            g["means"][slots] = P.to(g["means"].dtype)
            g["rotations"][slots] = _mat2q(Rn).to(g["rotations"].dtype)
            g["scales"][slots] = torch.log(s)[:, None].expand(-1, g["scales"].shape[-1]).to(g["scales"].dtype)
            op = torch.full((K,), float(c.hole_fill_opacity), device=dev).clamp(1e-4, 1 - 1e-4)
            g["opacities"][slots] = torch.log(op / (1 - op)).reshape(-1, *g["opacities"].shape[1:]).to(g["opacities"].dtype)
            g["shs_dc"][slots] = ((rgb - 0.5) / _C0).reshape(K, *g["shs_dc"].shape[1:]).to(g["shs_dc"].dtype)
            g["shs_rest"][slots] = 0
            if "tex" in g:                                                         # ★ 11-28 面內亮度漸變：新放的顆粒不帶漸變
                g["tex"][slots] = 0
            _nz = getattr(self, "_noup_z", None)                                  # 補洞放的＝新位置 => 高度上限解除（sfm_vis_noup）
            if _nz is not None and _nz.shape[0] == g["means"].shape[0]:
                _nz[slots] = float("inf")
            _pf = getattr(self, "_pxf_log", None)                                 # 補洞放的＝新位置 => px_floor 不夾，等下次重算
            if _pf is not None and _pf.shape[0] == g["means"].shape[0]:
                _pf[slots] = float("-inf")
            _su = getattr(self, "_sfm_under", None)                               # 補洞放的＝新位置 => 地下票作廢
            if _su is not None and _su.shape[0] == g["means"].shape[0]:
                _su[slots] = 0
        self.replace_tensors_to_optimizers(gaussian_model, optimizers, inds=slots)    # 新點 Adam 歸零
        _st = getattr(gaussian_model, "_trim_state", None)
        if _st:
            for _k, _t in _st.items():
                if torch.is_tensor(_t) and _t.shape[0] == N:
                    _t[slots] = 0
        for _nm in ("_max_radii2D", "_max_tiles2D", "_absgrad_accum", "_occ_n", "_see_n", "_v5_free", "_v5_cov"):
            _t = getattr(self, _nm, None)
            if torch.is_tensor(_t) and _t.shape[0] == N:
                _t[slots] = 0
        dead_mask = dead_mask.clone(); dead_mask[slots] = False                   # 用掉的死顆粒不再交給 relocation
        if dem:
            self._hfd_report(global_step, pl_module, Wm, holes, K)
        if not getattr(self, "_hf_announced", False) or global_step % 2000 == 0:
            fac = float((Rn[:, 2, 2].abs() < 0.3).float().mean())
            print(f"[hole-fill] {'✅ 首次觸發' if not getattr(self, '_hf_announced', False) else '　'} step {global_step}："
                  f"A 像素 {float(A.float().mean()):.3f}、洞 {int(holes.sum()):,}、看穿 {int(deeper.sum()):,} => 放 {K:,} 顆"
                  f"（死顆粒 {min(n_dead, K):,}、低 opacity 改用 {max(K - n_dead, 0):,}）；大小中位 {float(s.median()):.4f}、立面 {100 * fac:.0f}%", flush=True)
            self._hf_announced = True
        return dead_mask

    def _hfd_report(self, global_step, pl_module, Wm, holes, K):
        """★ 11-11 需求地圖補貨的可觀測性：首次與每 2000 步印——有上限的像素比例、W 平均、W > 0.05 的像素比例、這次放了幾顆。"""
        if getattr(self, "_hfd_announced", False) and global_step % 2000 != 0:
            return
        cap = getattr(getattr(pl_module, "metric", None), "_cap_map_cur", None)
        has_any = False
        if cap is not None and Wm is not None and cap.numel() == Wm.numel():
            has = cap.reshape(Wm.shape) > 0
            has_any = bool(has.any())
            fr = float(has.float().mean())
            wm = float(Wm[has].mean()) if has_any else 0.0
            w5 = float((Wm[has] > 0.05).float().mean()) if has_any else 0.0
            st = f"有上限的像素 {100 * fr:.1f}%、其中 W 平均 {wm:.4f}、W>0.05 {100 * w5:.2f}%、W>0 的像素 {int((Wm > 0).sum()):,}"
        else:
            st = "⚠⚠ 拿不到 W" if Wm is None else f"W 平均 {float(Wm.mean()):.4f}（拿不到上限圖 => 以全畫面計）"
        first = not getattr(self, "_hfd_announced", False)
        print(f"[hole-fill-demand] {'✅ 首次觸發' if first and has_any else '　'} step {global_step}：{st}、"
              f"α<0.5 的洞 {int(holes.sum()):,} => 放 {K:,} 顆{'' if has_any else '（這張沒有上限像素，等下一次）'}", flush=True)
        if has_any or Wm is None:                                             # 有上限像素的那一次才算首次觸發（11-11 冒煙第一次剛好 0%）
            self._hfd_announced = True

    def _merge_window(self, global_step: int) -> bool:
        c = self.config
        hi = int(getattr(c, "merge_until_iter", -1) or -1)
        return global_step >= int(getattr(c, "merge_from_iter", 3000)) and (hi <= 0 or global_step <= hi)

    def _merge_px_len(self, gaussian_model, n0: int):
        """merge_px 用：每顆「最近可見訓練相機裡 1 像素」的長度（px_floor 快取 exp(_pxf_log)/px_floor）；沒開 merge_px 或拿不到 => None。"""
        if float(getattr(self.config, "merge_px_k", -1.0)) <= 0:
            return None
        fl = getattr(self, "_pxf_log", None); kappa = float(getattr(self.config, "px_floor", 0.0) or 0.0)
        if fl is None or fl.shape[0] != n0 or kappa <= 0:
            if not getattr(self, "_mpx_warned", False):
                self._mpx_warned = True
                print("⚠⚠ [merge-px] 拿不到 px_floor 的像素長度（沒開 px_floor 或長度不對）=> 這次合併不併任何配對", flush=True)
            return torch.zeros(n0, device=gaussian_model.gaussians["means"].device)
        return torch.exp(fl) / kappa

    def _merge_event(self, gaussian_model, optimizers, global_step: int, prune: bool):
        """一次訓練中合併（`merge_ops.merge_step`）。合併結果寫回 i、i 的 Adam 狀態重設。
        prune=False：回傳 j 的遮罩（呼叫端併進 dead_mask 交給 relocation；N 不變）。
        prune=True：直接刪 j（N 減少）、`_cap_cut` 加上刪掉的顆數（增生不補回）、清掉長度跟 N 走的視窗；回傳 None。"""
        from .merge_ops import merge_step
        n0 = gaussian_model.n_gaussians
        _prio = None
        _me = float(getattr(self.config, "sfm_merge_eps", 1.0) or 1.0)
        _r = float(getattr(self.config, "sfm_birth_radius", 0.0) or 0.0)
        if _me < 1.0 and _r > 0 and getattr(self, "_sfm_grid", None) is not None:   # ★ 2026-11-05 偏離 SfM 的配對先併
            _far = self._sfm_dist(gaussian_model.gaussians["means"]) > _r
            _prio = torch.where(_far, torch.full_like(_far, _me, dtype=torch.float), torch.ones_like(_far, dtype=torch.float))
            if not getattr(self, "_sfm_merge_announced", False):
                self._sfm_merge_announced = True
                print(f"[sfm-merge] ✅ 首次觸發 step {global_step}：離 SfM > {_r * 100:.1f} m 的 {int(_far.sum()):,}／{n0:,} 顆，配對成本 × {_me:g}", flush=True)
        _mf = float(self.config.merge_max_frac)
        _rt = float(getattr(self.config, "merge_frac_ramp_to", -1.0) or -1.0)
        if _rt > 0:
            _iv = int(getattr(self.config, "merge_interval", 0) or 0); _f = int(getattr(self.config, "merge_from_iter", 3000))
            _hi = int(getattr(self.config, "merge_until_iter", -1) or -1)
            if _hi <= 0 or _iv <= 0:
                raise ValueError("merge_frac_ramp_to 需要 merge_until_iter > 0 與 merge_interval > 0（排程要知道最後一次事件在哪）")
            _f0 = -(-_f // _iv) * _iv; _last = (_hi // _iv) * _iv              # 窗口內第一次／最後一次事件的步數
            _t = 1.0 if _last <= _f0 else min(max((global_step - _f0) / (_last - _f0), 0.0), 1.0)
            _mf = _mf + (_rt - _mf) * _t
            print(f"[merge-ramp] {'✅ 首次觸發 ' if not getattr(self, '_mramp_announced', False) else '　'}step {global_step}：額度 {_mf:.3f}"
                  f"（{self.config.merge_max_frac:g} → {_rt:g}，事件 {_f0}～{_last}、之後精修到結束）", flush=True)
            self._mramp_announced = True
        if bool(getattr(self.config, "merge_prio_vc", False)):
            _pv = self._merge_vc_prio(gaussian_model, n0, global_step)
            if _pv is not None:
                _prio = _pv if _prio is None else _prio * _pv
        _mI, _mJ, _minfo = merge_step(gaussian_model, k=int(self.config.merge_k), max_frac=_mf,
                                      color_tol=float(self.config.merge_color_tol),
                                      chunk=int(getattr(self.config, "merge_chunk", 1 << 19)),
                                      exclude=self._merge_exclude(gaussian_model, n0), prio=_prio,
                                      opacity_mode=str(getattr(self.config, "merge_opacity", "union") or "union"),
                                      render_eps=float(getattr(self.config, "merge_render_eps", -1.0)),
                                      as_trim=bool(getattr(self.config, "merge_as_trim", False)),
                                      tex_tol=float(getattr(self.config, "merge_tex_tol", -1.0)),
                                      line=bool(getattr(self.config, "merge_line", False)),
                                      line_tol=float(getattr(self.config, "merge_line_tol", 0.1)),
                                      px=self._merge_px_len(gaussian_model, n0), px_k=float(getattr(self.config, "merge_px_k", -1.0)))
        out = None
        _as_trim = bool(_minfo.get("trim", False))
        if _mI.numel() > 0 and _as_trim:                                                      # ★ 11-13 只刪不併：留下的 i 一個參數都沒動
            dead = torch.zeros(n0, dtype=torch.bool, device=_mJ.device)
            dead[_mJ] = True
        if _mI.numel() > 0 and not _as_trim:
            self._sfmn_snap(gaussian_model, _mI, "合併", global_step)
            self.replace_tensors_to_optimizers(gaussian_model, optimizers, inds=_mI)          # 合併後的 i 重設 Adam 狀態
            _nz = getattr(self, "_noup_z", None)                                              # 合併後的 i 位置變了 => 高度上限解除（sfm_vis_noup）
            if _nz is not None and _nz.shape[0] == n0:
                _nz[_mI] = float("inf")
            _su = getattr(self, "_sfm_under", None)                                           # 合併後的 i 位置變了 => 地下票作廢
            if _su is not None and _su.shape[0] == n0:
                _su[_mI] = 0
            dead = torch.zeros(n0, dtype=torch.bool, device=_mJ.device)
            dead[_mJ] = True
        if _mI.numel() > 0:
            if prune:
                self._prune_reason = "合併刪掉" if not _as_trim else "合併配對只刪不併"
                try:
                    self._prune_points(dead, gaussian_model, optimizers)
                finally:
                    self._prune_reason = None
                _acc = getattr(self, "_absgrad_accum", None)
                if _acc is not None and _acc.shape[0] == n0:
                    self._absgrad_accum = _acc[~dead]                                        # 這個區間的 |g| 跟著剪（增生取樣還要用）
                self._cap_cut = int(getattr(self, "_cap_cut", 0) or 0) + int(_mJ.numel())
                self._max_radii2D = None
                self._max_tiles2D = None                                                     # N 變了，舊視窗長度對不上
            else:
                out = dead
        tail = (f"j 刪掉 => N {n0:,} -> {gaussian_model.n_gaussians:,}；cap 累計扣 {int(getattr(self, '_cap_cut', 0) or 0):,}"
                if prune else "j 交給 relocation 搬走")
        print(f"[merge] {'✅ 首次觸發' if not getattr(self, '_merge_announced', False) else '　'} step {global_step}："
              f"{'只刪不併（merge_as_trim）' if _as_trim else '合併'} {_minfo.get('pairs', 0):,} 對（立面 {100 * _minfo.get('facade', 0):.0f}%；長軸中位 {_minfo.get('len_before', 0):.4f} -> "
              f"{_minfo.get('len_after', 0):.4f}；互為最佳 {_minfo.get('mutual', 0):,} 對"
              f"{'（其中線狀 %d 對）' % _minfo['line_pairs'] if _minfo.get('line_pairs') else ''}"
              f"{'、渲染誤差中位 %.3f' % _minfo['err_med'] if _minfo.get('err_med') == _minfo.get('err_med') else ''}），{tail}", flush=True)
        self._merge_announced = True
        if bool(getattr(self.config, "merge_vis_under", False)):                            # ★ 11-10 v4 判準搬進合併事件
            _u = self._merge_vis_under(gaussian_model, optimizers, global_step, prune)
            if _u is not None:
                out = _u if out is None else (out | _u)
        return out

    @staticmethod
    def _morton_code(xyz: torch.Tensor) -> torch.Tensor:
        """每軸 21 位元（以 0.5%～99.5% 分位當範圍、超出的夾到邊界）交錯成 63 位元 Morton 碼。"""
        x = xyz.detach().float()
        sub = x[torch.randperm(x.shape[0], device=x.device)[:1_000_000]] if x.shape[0] > 1_000_000 else x
        lo, hi = torch.quantile(sub, 0.005, dim=0), torch.quantile(sub, 0.995, dim=0)
        q = ((x - lo) / (hi - lo).clamp_min(1e-12) * float((1 << 21) - 1)).round().clamp(0, (1 << 21) - 1).long()

        def part1by2(v):
            v = v & 0x1fffff
            v = (v | (v << 32)) & 0x1f00000000ffff
            v = (v | (v << 16)) & 0x1f0000ff0000ff
            v = (v | (v << 8)) & 0x100f00f00f00f00f
            v = (v | (v << 4)) & 0x10c30c30c30c30c3
            v = (v | (v << 2)) & 0x1249249249249249
            return v
        return part1by2(q[:, 0]) | (part1by2(q[:, 1]) << 1) | (part1by2(q[:, 2]) << 2)

    @torch.no_grad()
    def _morton_reorder(self, gaussian_model, optimizers, global_step: int, pl_module, batch) -> None:
        n = gaussian_model.n_gaussians
        perm = torch.argsort(self._morton_code(gaussian_model.get_xyz))
        st = getattr(gaussian_model, "_trim_state", None) or {}
        first = not getattr(self, "_morton_announced", False)

        def snap():
            return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}

        def render():
            cam = batch[0]
            bg = torch.zeros(3, device=gaussian_model.get_xyz.device)
            return pl_module.renderer(cam, gaussian_model, bg_color=bg)["render"].float()

        if first:
            s0 = snap()
            img0 = render()
            st.clear(); st.update(s0)          # 自檢那一次渲染不能進累加式 V/C
        moved = []
        gaussian_model.properties = Utils.prune_properties(perm, gaussian_model, optimizers)
        # ⚠ 重排發生在 add_new_gs 之後：逐顆狀態可能還是加點前的長度（新顆粒接在尾端）。
        #   `_trim_state` 之後會在尾端補 0 而不是重設 => 不先補齊再排列，累加式 V/C 會對到錯的顆粒（10-24 功能測試抓到：印出「搬 無」）。
        #   => 比 N 短的先在尾端補 0（與 `_trim_state` 的補法相同）再排列；比 N 長的不該發生，直接丟掉讓它重建。
        for k in list(st.keys()):
            t = st[k]
            if not torch.is_tensor(t) or t.dim() == 0:
                continue
            if t.shape[0] < n:
                # ★ 12-05 trim_unseen 的 U 補 1（剛出生的先當看過；補 0 會讓同一步的 unseen 剪枝把這批新顆粒全刪，b1 檢查抓到 3k／6k／9k 各刪 1.6 萬～3 萬）
                _pad = torch.ones if k == "U" else torch.zeros
                t = torch.cat([t, _pad((n - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)])
                moved.append(f"{k}（補 {n - st[k].shape[0]:,}）")
            elif t.shape[0] > n:
                del st[k]
                moved.append(f"{k}（長度 {t.shape[0]:,} > N，丟棄）")
                continue
            else:
                moved.append(k)
            st[k] = t[perm]
        for _k in self._PER_PARTICLE:
            _t = getattr(self, _k, None)
            if _t is not None:
                setattr(self, _k, _t[perm] if _t.shape[0] == n else None)
        g = getattr(self, "_absgrad_accum", None)
        if g is not None:
            if g.shape[0] == n:
                self._absgrad_accum = g[perm]
                moved.append("absgrad")
            else:
                self._absgrad_accum = None        # 長度不符時下一步本來就會重設（自癒）；明確清掉，避免與排列後的順序混用
        self._morton_calls = getattr(self, "_morton_calls", 0) + 1
        if first:
            self._morton_announced = True
            s1 = snap()
            img1 = render()
            st.clear(); st.update(s1)
            d = (img1 - img0).abs()
            print(f"[morton] ✅ 首次觸發 step {global_step}：重排 {n:,} 顆；跟著搬的逐顆狀態 {moved or '無'}；"
                  f"自檢（同一相機重排前後）渲染最大差 {float(d.max()):.2e}、不同像素 {float((d > 0).float().mean()) * 100:.3f}%", flush=True)
        elif self._morton_calls % 5 == 0 or global_step + self.config.densification_interval >= self.config.densify_until_iter:
            print(f"[morton] step {global_step}：第 {self._morton_calls} 次重排（{n:,} 顆；搬 {moved or '無'}）", flush=True)

    _max_radii2D: torch.Tensor = None
    _max_tiles2D: torch.Tensor = None      # 2026-09-21：精確 binning 成本的同語意視窗
    _vpc_contrib: torch.Tensor = None   # cached multi-view contribution (value)
    _vpc_step: int = -1
    _ac_score: torch.Tensor = None
    _last_camera = None

    def _dar_report(self, global_step: int) -> None:
        """so a silent no-op is distinguishable from a mechanism that never ran: the 1700-step
        smoke printed nothing because %1500==0 landed on a densify-event step, where
        screen-size pruning has just cleared the radii window."""
        if global_step % 500 == 1:
            st = self._dar_stats
            print(f"[DAR-cost] step {global_step}: SKIPPED this step "
                  f"applied={st['applied']} skip(radii/v/lr)={st['no_radii']}/{st['no_v']}/{st['no_lr']}")


    _err_score: torch.Tensor = None
    _tc_last = None      # (n_hit, n_cand) of the last transparent-corrector event

    @torch.no_grad()
    @torch.no_grad()
    def _err_triggered_unlock(self, gaussian_model, optimizers, global_step: int) -> None:
        """把「持續高誤差 + 高不透明」的粒子壓回半透明，讓它們身後的幾何重新收到梯度。

        RTG-SLAM B4（stable->unstable reversion）的想法在 MCMC 上的對應物。見設定項
        `err_unlock_frac` 的 docstring 與 研究總覽 §11.7。
        """
        # ★ AC 導向的強制縮小（§11.82）：繞過取樣瓶頸，直接壓 footprint
        _sh = self.config.ac_shrink
        if _sh > 0 and self._ac_score is not None:
            a = self._ac_score
            if a.shape[0] == gaussian_model.n_gaussians and float(a.sum()) > 0:
                k = max(1, int(round(self.config.ac_shrink_frac * a.numel())))
                thr = torch.topk(a, k).values[-1]
                hit = a >= thr
                n_hit = int(hit.sum())
                # ⚠⚠ 2026-09-04 第二次修：**「反覆乘 0.5 + 下限」在結構上就是錯的**。
                # 第一版無下限：step 14999 時 15.19% 的粒子 scale < 1e-4。
                # 第二版下限 = median/50：**下限本身失控下滑**
                #   step 3000 -> 18000：3.64e-4 / 3.75e-4 / 3.06e-4 / 2.61e-4 / 2.14e-4 / 1.78e-4
                #   縮小的顆數同時 6,753 -> 41,660  ⇒ 13.96% 仍 < 1e-4。
                #   成因：下限綁在 median 上，而**縮小本身會壓低 median** ⇒ 正回饋。
                #   ⇒ **不可把安全限綁在這個機制自己會破壞的量上。**
                #
                # ✅ 第三版：**縮到絕對目標，不做乘法累積**。
                # 目標由機制本身推出：梯度抵消發生在「footprint 跨越多個像素、
                # 而殘差在其上正負相消」⇒ 要脫離盲區就是讓**投影半徑降到約 target_px**。
                # 於是 scale = target_px * z / (3 * fx)（3-sigma 半徑的反解），且**只縮不放**。
                # 這個運算是**冪等**的：套用兩次與一次相同 ⇒ 不會累積、不需要下限。
                cam0 = getattr(self, "_last_camera", None)
                if cam0 is not None:
                    with torch.no_grad():
                        pc = gaussian_model.get_xyz @ cam0.R.T + cam0.T
                        z = pc[:, 2].clamp_min(0.2)
                        tgt = self.config.ac_shrink_target_px * z / (3.0 * float(cam0.fx))
                        cur = gaussian_model.get_scales().max(dim=1).values
                        # 只對「命中且目前比目標大」的做，且直接設到目標（非乘法）
                        hit = hit & (cur > tgt)
                        n_hit = int(hit.sum())
                        if n_hit > 0:
                            ratio = (tgt[hit] / cur[hit]).clamp(max=1.0)
                            gaussian_model.scales.data[hit] += torch.log(ratio).unsqueeze(-1)
                            if global_step % 3000 == 0:
                                print(f"[ac-shrink] step {global_step}: {n_hit} 顆縮到 "
                                      f"{self.config.ac_shrink_target_px:.1f}px（AC 前 "
                                      f"{100 * self.config.ac_shrink_frac:.0f}%，冪等，不累積）")

        f = self.config.err_unlock_frac
        e = self._err_score
        if f <= 0 or e is None or e.numel() == 0:
            return
        o = gaussian_model.get_opacities().squeeze(-1)
        if o.shape[0] != e.shape[0]:
            return                                   # 拓樸剛變過，這個窗口不可用
        cand = o > self.config.err_unlock_min_opacity
        n_cand = int(cand.sum())
        if n_cand == 0:
            return
        k = max(1, int(round(f * n_cand)))
        # 只在候選之中挑誤差最高的 k 顆（不是全族群 —— 低 opacity 的沒擋住任何東西）
        thr = torch.topk(e[cand], k).values[-1]
        hit = cand & (e >= thr)
        n_hit = int(hit.sum())
        if n_hit == 0:
            return
        target = torch.logit(torch.tensor(
            self.config.err_unlock_to, device=o.device, dtype=torch.float32))
        raw = gaussian_model.get_property("opacities")
        raw[hit] = target.to(raw.dtype)
        # ⚠ 只改值不重置 Adam 狀態，動量會在幾步內把 opacity 推回去（機制會靜默失效）。
        # MCMC 自己的 relocation 也是這樣處理的（mcmc_density_controller.py:298）。
        self.replace_tensors_to_optimizers(gaussian_model, optimizers=optimizers, inds=hit)
        print(f"[err-unlock] step {global_step}: {n_hit} 顆高誤差高不透明粒子壓回 "
              f"opacity {self.config.err_unlock_to} (候選 {n_cand}, 取前 {f:.0%})")

    def _accumulate_error_score(self, outputs, batch, gaussian_model) -> None:
        """Per-primitive tally of unexplained error at its screen position; see the
        err_guided_densify docstring. Cheap: one avg_pool over the frame plus an O(N) gather."""
        try:
            render = outputs.get("render", None)
            camera, image_info, _ = batch
            gt = image_info[1]
            if render is None or gt is None:
                return
            err = (render.detach() - gt).abs().mean(0, keepdim=True)[None]      # [1,1,H,W]
            tile = torch.nn.functional.avg_pool2d(err, 16, ceil_mode=True)[0, 0]  # [gy,gx]
            gy, gx = tile.shape
            means = gaussian_model.get_xyz.detach()
            pc = means @ camera.R.T + camera.T
            z = pc[:, 2].clamp_min(0.2)
            W, H = int(camera.width), int(camera.height)
            u = (float(camera.fx) * pc[:, 0] / z + W / 2).div(16).long().clamp(0, gx - 1)
            v = (float(camera.fy) * pc[:, 1] / z + H / 2).div(16).long().clamp(0, gy - 1)
            e = tile[v, u]
            e = torch.where(pc[:, 2] > 0.2, e, torch.zeros_like(e))             # behind camera: no claim
            n = gaussian_model.n_gaussians
            if self._err_score is None or self._err_score.shape[0] != n or self._err_score.device != e.device:
                self._err_score = torch.zeros_like(e)                           # self-heal on topology change
            self._err_score += e
        except Exception:
            pass                                    # a diagnostic must never take the run down

    @torch.no_grad()
    def _accumulate_ac_score(self, outputs, batch, gaussian_model) -> None:
        """逐顆累積「投影位置所在 tile 的**殘差高頻能量**」。

        與 `_accumulate_error_score` 的唯一差別是訊號的定義：
            DC（舊）  avg_pool(|render - gt|)          <- 整片偏移時大；天花板 1.22x
            AC（本）  std(render - gt) within tile     <- **殘差振盪**時大，即結構缺失
        用 `std = sqrt(E[e^2] - E[e]^2)` 兩次 avg_pool 求得，成本與舊版同量級。
        """
        try:
            render = outputs.get("render", None)
            camera, image_info, _ = batch
            gt = image_info[1]
            if render is None or gt is None:
                return
            self._last_camera = camera        # ac_shrink 需要它把目標像素半徑反解成 scale
            e = (render.detach() - gt).mean(0, keepdim=True)[None]        # 有號、灰階 [1,1,H,W]
            m1 = torch.nn.functional.avg_pool2d(e, 16, ceil_mode=True)
            m2 = torch.nn.functional.avg_pool2d(e * e, 16, ceil_mode=True)
            tile = (m2 - m1 * m1).clamp_min(0).sqrt()[0, 0]               # 逐 tile 的 AC 能量
            gy, gx = tile.shape
            pc = gaussian_model.get_xyz.detach() @ camera.R.T + camera.T
            z = pc[:, 2].clamp_min(0.2)
            W, H = int(camera.width), int(camera.height)
            u = (float(camera.fx) * pc[:, 0] / z + W / 2).div(16).long().clamp(0, gx - 1)
            v = (float(camera.fy) * pc[:, 1] / z + H / 2).div(16).long().clamp(0, gy - 1)
            a = torch.where(pc[:, 2] > 0.2, tile[v, u], torch.zeros_like(z))
            n = gaussian_model.n_gaussians
            if self._ac_score is None or self._ac_score.shape[0] != n \
                    or self._ac_score.device != a.device:
                self._ac_score = torch.zeros_like(a)                      # N 變動時自癒
            self._ac_score += a
        except Exception:
            pass                                    # 診斷/取樣訊號不得讓跑次死掉

    @torch.no_grad()
    def _report_densify_blindness(self, gaussian_model, global_step: int) -> None:
        """How much does opacity-sampling already correlate with where the error is?

        add_new_gs draws parents with probability proportional to opacity, so the error density a
        sampled parent sees is E[e] = sum(o*e)/sum(o). Compare against the plain population mean.
        ~1.0 means opacity is blind to error and steering has something to gain; >1 means opacity
        is already a decent proxy and the expected win is small. Computing the expectation in
        closed form avoids having to intercept the sampler.
        """
        e = self._err_score
        if e is None or e.numel() == 0 or float(e.sum()) <= 0:
            return
        o = gaussian_model.get_opacities().detach().squeeze(-1)
        if o.shape[0] != e.shape[0]:
            return
        base = float(e.mean())
        if base <= 0:
            return
        opa_w = float((o * e).sum() / o.sum().clamp_min(1e-12))
        top = e.topk(max(1, e.numel() // 20)).values.mean()                     # what a perfect sampler would see
        print(f"[densify-blind] step {global_step}: err@opacity-sampled/mean = {opa_w / base:.3f} "
              f"(1.00 = blind)  ceiling(top5%)/mean = {float(top) / base:.2f}  "
              f"err[mean/max]={base:.4f}/{float(e.max()):.4f}")

    @torch.no_grad()
    def _vpc_report(self, gaussian_model, global_step: int) -> None:
        """退化定理的前提檢驗：按 v/c 剪，比按 v 剪多省多少成本？（只讀，不剪枝）

        v = 多視角 Σ(T·α)/覆蓋像素（`_measure_multiview_contribution`，24 視角取樣）
        c = 區間內最大螢幕半徑^2（∝ tile 足跡 ∝ binning 成本）
        兩者都是既有機制在用的訊號，不需要 CUDA 改動。
        """
        if global_step % self.config.vpc_report != 0:
            return
        n = gaussian_model.n_gaussians
        radii = self._max_radii2D
        if radii is None or radii.shape[0] != n or float(radii.max()) <= 0:
            print(f"[vpc] step {global_step}: 沒有 radii 視窗 —— 需要 screen_size_prune_px > 0")
            return
        v = self._measure_multiview_contribution(gaussian_model)
        if v is None or v.shape[0] != n:
            print(f"[vpc] step {global_step}: 取不到 value")
            return
        if self.config.exact_tile_cost and self._max_tiles2D is not None \
                and self._max_tiles2D.shape[0] == n:
            c = self._max_tiles2D.float().clamp_min(1.0)          # 精確：就是 tile 數本身
        else:
            c = radii.float().clamp_min(1.0) ** 2                  # 代理：見 exact_tile_cost 的說明

        def rank(x):
            r = torch.empty_like(x)
            r[x.argsort()] = torch.arange(x.numel(), dtype=x.dtype, device=x.device)
            return r

        # ⚠ 2026-08-26 修正：第一版在全體上比，但**零值粒子超過 10%**（`_measure_multiview_contribution`
        # 只取樣 24 個視角，加上 EXACT_SUPPORT 讓 o<=1/255 完全不進 binning）=> 兩種排序的
        # 最低 10% 都是同一批零值（0/c 還是 0）=> 比較是空的（實測兩邊都是 2.36% / 0.00%）。
        # 現在：零值另外報，所有統計只在 v > 0 的子集上做。
        nz = v > 0
        n_nz = int(nz.sum())
        print(f"[vpc] step {global_step}: N={n} 零值={100*(1-n_nz/max(n,1)):.1f}% "
              f"（零值的 v 與 v/c 排序相同 => 必須排除才有鑑別力）")
        if n_nz < 1000:
            print("      非零粒子太少，無法比較")
            return
        v, c = v[nz], c[nz]
        rv, rc = rank(v), rank(c)
        rho = float(((rv - rv.mean()) * (rc - rc.mean())).sum()
                    / (rv.std(unbiased=False) * rc.std(unbiased=False) * n_nz).clamp_min(1e-12))
        lv, lc = torch.log(v), torch.log(c)
        pear = float(((lv - lv.mean()) * (lc - lc.mean())).mean()
                     / (lv.std(unbiased=False) * lc.std(unbiased=False)).clamp_min(1e-12))
        vpc = v / c
        C, V = c.sum().clamp_min(1e-12), v.sum().clamp_min(1e-12)
        print(f"      非零 {n_nz} 顆：rho(v,c)={rho:+.3f} pearson(log v,log c)={pear:+.3f} "
              f"v/c 跨度={float(vpc.max()/vpc.min()):.2e}   （v=kappa*c 要求 rho≈1、跨度≈1）")
        for frac in (0.10, 0.30):
            k = max(1, int(n_nz * frac))
            m_v = torch.zeros(n_nz, dtype=torch.bool, device=v.device)
            m_v[v.topk(k, largest=False).indices] = True      # trim 現在做的事
            m_p = torch.zeros(n_nz, dtype=torch.bool, device=v.device)
            m_p[vpc.topk(k, largest=False).indices] = True    # 成本感知版
            cs_v, cs_p = float(c[m_v].sum() / C), float(c[m_p].sum() / C)
            vl_v, vl_p = float(v[m_v].sum() / V), float(v[m_p].sum() / V)
            ov = float((m_v & m_p).sum()) / k
            print(f"      剪最低 {100*frac:.0f}%：按 v 省成本 {100*cs_v:5.2f}% 損價值 {100*vl_v:5.2f}% ｜ "
                  f"按 v/c 省成本 {100*cs_p:5.2f}% 損價值 {100*vl_p:5.2f}% ｜ "
                  f"成本 {cs_p/max(cs_v,1e-12):5.2f}x 價值代價 {vl_p/max(vl_v,1e-12):5.2f}x 重疊 {100*ov:.0f}%")
        # ⚠ 2026-08-26：原本寫「成本倍率 >> 價值代價倍率 才算有自由度」，**那是錯的測法** ——
        # 兩種方法落在成本軸的完全不同位置（按 v 剪 10% 只砍 6.75% 成本，按 v/c 砍 49.6%），
        # 比「倍率的倍率」沒有意義。正確的問法是**等成本節省下誰損失的價值少**。
        print(f"      判讀：比較同一個成本節省水準下的價值損失（按 v 要剪更多顆才追得上 v/c 的成本節省）；"
              f"rho(v,c) 接近 1 才是退化")

    @torch.no_grad()
    def _absgrad_report(self, outputs, gaussian_model, global_step: int) -> None:
        """AbsGS 絕對值位置梯度 vs MCMC 現行的 opacity —— 排出來的名次有沒有實質差別？

        只讀，不改變任何行為。需要光柵器以 `ABSGRAD 1` 編譯（見 `absgrad_report` 的說明）。

        決策相關的問題不是「碰撞存不存在」而是「換了訊號會不會換掉增生的位置」：
        若 top-10% 幾乎重疊、rho 接近 1，這條線就沒有意義，不必再花 GPU。
        另外報 |g| 與螢幕足跡的相關 —— AbsGS 的主張是被它抓到的正是**大**粒子。
        """
        vp = outputs.get("viewspace_points")
        g = getattr(vp, "grad", None) if vp is not None else None
        if g is None or g.shape[-1] < 3:
            return
        a = g[:, 2].detach().abs()
        buf = getattr(self, "_absgrad_accum", None)
        if buf is None or buf.shape[0] != a.shape[0]:
            buf = torch.zeros_like(a)                 # N 變動時自癒（trim/relocate/add 都會變）
        self._absgrad_accum = buf + a
        # ⚠ 2026-08-27：`absgrad_densify > 0` 但 `absgrad_report == 0` 時，
        # 原本的 `global_step % 0` 直接 ZeroDivisionError（`agd_b12` 連死兩次）。
        # 累積發生在上一行、在這個檢查**之前** ⇒ 只要守住取模，densify 用途照常拿得到 `|g|`。
        if self.config.absgrad_report <= 0 or global_step % self.config.absgrad_report != 0:
            return
        e = self._absgrad_accum
        if float(e.sum()) <= 0:
            print(f"[absgrad] step {global_step}: 全為 0 —— 光柵器沒有以 ABSGRAD=1 重編，"
                  f"或 .so 沒有真的換掉（確認 mtime）")
            self._absgrad_accum = None
            return
        o = gaussian_model.get_opacities().detach().squeeze(-1)
        if o.shape[0] != e.shape[0]:
            self._absgrad_accum = None
            return

        def rank(v):
            r = torch.empty_like(v)
            r[v.argsort()] = torch.arange(v.numel(), dtype=v.dtype, device=v.device)
            return r

        ra, ro = rank(e), rank(o)
        rho = float(((ra - ra.mean()) * (ro - ro.mean())).sum()
                    / (ra.std(unbiased=False) * ro.std(unbiased=False) * ra.numel()).clamp_min(1e-12))
        k = max(1, e.numel() // 10)
        overlap = len(set(e.topk(k).indices.tolist()) & set(o.topk(k).indices.tolist())) / k
        zero = float((e <= 0).float().mean())
        # ★ 天花板（2026-08-26，`egd_b12` 的教訓）：`_report_densify_blindness` 量到
        # 我方誤差分數的 `ceiling(top5%)/mean` 只有 **1.22** —— 完美取樣器也只能看到
        # 1.22 倍的平均誤差 ⇒ 「往誤差高處增生」本來就沒什麼可賺，實測也確實淨負
        # （egd_b12 26.271 vs sched30 26.377）。但那是**我方誤差分數**的天花板：它把
        # |render-gt| 池化到 16px tile、在投影中心取值、**不乘足跡** ⇒ 分數天生就平。
        # 這裡對 |g| 算同一個量：若也 ~1.2，整個「誤差導向增生」家族就死了；
        # 若明顯更高，代表 1.22 只是我方訊號做得爛，AbsGS 那條線還活著。
        mean_e = e.mean().clamp_min(1e-30)
        k5 = max(1, e.numel() // 20)
        ceil5 = float(e.topk(k5).values.mean() / mean_e)
        opa_w = float((o * e).sum() / o.sum().clamp_min(1e-12) / mean_e)
        line = (f"[absgrad] step {global_step}: N={e.numel()} rho(|g|, opacity)={rho:+.3f} "
                f"top10%重疊={100*overlap:.1f}% 零值={100*zero:.1f}% "
                f"|g|@opacity取樣/平均={opa_w:.3f}(1.00=盲) "
                f"天花板(top5%)/平均={ceil5:.2f}  <- 誤差分數版只有 1.22 "
                f"|g|[中位/最大]={float(e.median()):.3e}/{float(e.max()):.3e}")
        r2 = getattr(self, "_max_radii2D", None)
        if r2 is not None and r2.shape[0] == e.shape[0] and float(r2.max()) > 0:
            rr = rank(r2.float())
            rho_r = float(((ra - ra.mean()) * (rr - rr.mean())).sum()
                          / (ra.std(unbiased=False) * rr.std(unbiased=False) * ra.numel()).clamp_min(1e-12))
            line += f" rho(|g|, 螢幕半徑)={rho_r:+.3f}"
        print(line)
        self._absgrad_accum = None

    @torch.no_grad()
    def _dar_cost_decay(self, outputs, batch, gaussian_model, global_step: int, pl_module) -> None:
        """DAR-style decoupled cost-aware opacity regularization; see dar_lambda docstring
        and `紀錄/現行方案與公式.md` §1. Runs on the on_train_batch_end hook,
        i.e. AFTER optimizer.step(), so Adam's moments stay photometric-only (the decoupling).
        """
        cfg = self.config
        if cfg.dar_lambda <= 0:
            return
        n = gaussian_model.n_gaussians
        self._dar_stats = getattr(self, "_dar_stats", {"applied": 0, "no_radii": 0, "no_v": 0, "no_lr": 0})
        # Cost from ANALYTIC projection, not the rasterizer's radii window. The window is a
        # running max that is reset at every densify event, so for the ~150 steps after an
        # event most points read 0 and ĉ collapses to the storage floor — measured on the
        # first DAR smoke: ĉ median 0.10 (= floor) at steps 1001/1501 vs 0.79 mid-window,
        # i.e. a 150-step sawtooth in the pressure. Our own §1 defines c_i = Σ_v c_iv, and
        # a per-view analytic footprint is both closer to that and free of the window's
        # topology fragility. Shares projected_radius() with the dynamic-K load estimator.
        from internal.utils.strip_cameras import projected_radius
        opa = gaussian_model.gaussians["opacities"]

        # 1/√v̂ from Adam's second moment for the opacity parameter = inverse marginal
        # utility (how much the photometric loss cares about this primitive).
        v_hat = None
        for opt in pl_module.gaussian_optimizers:
            st = opt.state.get(opa, None)
            if st is not None and "exp_avg_sq" in st:
                v_hat = st["exp_avg_sq"]
                break
        if v_hat is None:
            self._dar_stats["no_v"] += 1
            self._dar_report(global_step)
            return                                   # first step: no moments yet
        v = v_hat.squeeze(-1)
        st = opt.state.get(opa, {})
        beta2 = 0.999
        for g in opt.param_groups:
            if g.get("name") == "opacities" and "betas" in g:
                beta2 = g["betas"][1]
        t = float(st.get("step", 0) or 0)
        if t > 0:                                    # Adam bias correction
            v = v / (1.0 - beta2 ** t)
        # u_i ∈ (0,1]: 1/√(v̂+ε) normalised BY ITS OWN BOUND 1/√ε, so λ has a readable scale
        # and the term degrades gracefully. ε sits INSIDE the sqrt as in AdamW-GS Eq.8 — with
        # it outside, 1/√v̂ reached 1e8 here and λ·ĉ·(1/√v̂) saturated dar_clip for 100% of
        # points at every λ down to 5e-4, flattening ĉ's 7x spread to 1.00x (i.e. degenerating
        # into exactly the uniform decay this mechanism replaces). Measured b12@30k.
        eps = max(cfg.dar_eps, 1e-30)
        u = (eps ** 0.5) / (v + eps).sqrt()

        # cost term. detach()-by-construction: radii is a plain buffer, so the resource cost is
        # an externally given constant for this step. Two compressions, both measured on
        # b12@30k (1M pts):
        #  (a) physical cap. A splat cannot cost more than the whole frame — rasterizer work is
        #      bounded by the tile/pixel count — so clamp r² at the screen diagonal². Needed
        #      because the projection Jacobian is singular as z->0: a surfel at z~0.02 reports
        #      r²~1e16, an artefact rather than a cost. Raw r² spans 5.8e11x; clamped, 52x.
        #      19.4% of points saturate, and the large/normal cost ratio still reads 19.9x.
        #  (b) log1p + median normalisation, so ĉ is O(1) and dar_lambda is scene-independent.
        #
        # NOT used: the min(s)/max(s) "flatness discount" (a 3DGS-oriented idea resting on
        # 2DGS's finding that real surfaces flatten to discs). Our surfels carry scales [N,2] —
        # the third axis is identically zero, so flatness is not a degree of freedom here and
        # min/max only measures in-plane elongation. Measured on b12: r>2000px 0.852 vs
        # o>0.7 real surface 0.786 — no separation, and inverted, so the discount would tax
        # real surfaces harder than monsters.
        # from the camera, NOT outputs: on_train_batch_end receives Lightning's STEP_OUTPUT
        # (the loss dict), which has no "render" key — verified by a 1-minute smoke that
        # died on KeyError before any GPU time was spent.
        camera = batch[0]
        H, W = int(camera.height), int(camera.width)
        # same accessors as the dynamic-K caller: get_xyz is a property, get_scales() is
        # already activated (gaussian.py:147 scale_activation(self.scales))
        radii = projected_radius(gaussian_model.get_xyz.detach(),
                                 gaussian_model.get_scales().detach(), camera)
        area = (radii.float() ** 2).clamp(max=float(H * H + W * W))
        med = torch.median(area[area > 0]) if bool((area > 0).any()) else area.new_tensor(1.0)
        c_hat = cfg.dar_cost_storage + torch.log1p(area / med.clamp_min(1e-12))

        lr_o = None
        for opt in pl_module.gaussian_optimizers:
            for g in opt.param_groups:
                if g.get("name") == "opacities":
                    lr_o = g["lr"]
        if lr_o is None:
            self._dar_stats["no_lr"] += 1
            self._dar_report(global_step)
            return

        stride = (cfg.dar_lambda * c_hat * u).clamp(max=cfg.dar_clip)
        opa.sub_((lr_o * stride).unsqueeze(-1))       # opacities are logits: subtract = decay
        self._dar_stats["applied"] += 1
        if global_step % 500 == 1:                    # +1 offset: never a densify-event step
            o_now = torch.sigmoid(opa.detach().squeeze(-1))
            sat = float((cfg.dar_lambda * c_hat * u >= cfg.dar_clip).float().mean())
            print(f"[DAR-cost] step {global_step}: applied={self._dar_stats['applied']} "
                  f"skip(radii/v/lr)={self._dar_stats['no_radii']}/{self._dar_stats['no_v']}/{self._dar_stats['no_lr']} "
                  f"c_hat[min/med/max]={float(c_hat.min()):.2f}/{float(c_hat.median()):.2f}/{float(c_hat.max()):.2f} "
                  f"u[med]={float(u.median()):.3f} "
                  f"stride[med/max]={float(stride.median()):.4f}/{float(stride.max()):.4f} "
                  f"clipped={100*sat:.1f}% | o<0.005={100*float((o_now<0.005).float().mean()):.1f}% "
                  f"o<0.05={100*float((o_now<0.05).float().mean()):.1f}%")

    def _relocate_probs(self, gaussian_model, alive_indices):
        probs = gaussian_model.get_opacities()[alive_indices, 0]
        w = float(getattr(self.config, "relocate_absgrad", 0.0) or 0.0)
        if w <= 0:
            return probs
        g = getattr(self, "_absgrad_accum", None)
        if g is None or g.shape[0] != gaussian_model.n_gaussians or float(g.sum()) <= 0:
            if not getattr(self, "_reloc_ab_warned", False):
                self._reloc_ab_warned = True
                print("⚠⚠ [relocate-absgrad] 拿不到 |g|（absgrad_densify／absgrad_report 沒開，或光柵器沒算）=> 這次退回只按 opacity")
            return probs
        ga = g[alive_indices]
        if not getattr(self, "_reloc_ab_announced", False):
            self._reloc_ab_announced = True
            print(f"[relocate-absgrad] ✅ 首次觸發：w={w}，|g| ceiling(top5%)/mean = "
                  f"{float(torch.topk(ga, max(1, ga.numel() // 20)).values.mean() / ga.mean().clamp_min(1e-30)):.2f}x")
        return probs * (1.0 + w * ga / ga.mean().clamp_min(1e-30))

    def _value_per_cost_mask(self, gaussian_model, global_step: int):
        """Bottom-`vpc_prune_frac` mask by v/c, or None when disabled/unavailable.

        value  = multi-view mean alpha-blending contribution Σ(T·α)/covered_px, refreshed
                 every `vpc_interval` steps via the rasterizer's record_transmittance path
                 (same signal the contribution-trim already uses, so no CUDA change).
        cost   = max screen radius^2 over the interval (∝ tile footprint ∝ binning bytes),
                 reusing the max-radii window kept for screen_size_prune.
        """
        cfg = self.config
        if cfg.vpc_prune_frac <= 0:
            return None
        n = gaussian_model.n_gaussians
        if getattr(cfg, "vpc_running", False):
            # ★ 2026-11-27 最新 V/C（訓練中累加；與剪枝同一份）
            st = getattr(gaussian_model, "_trim_state", None) or {}
            V, C = st.get("V"), st.get("C")
            nv = int(st.get("views", 0))
            if V is None or C is None or V.shape[0] > n or C.shape[0] > n:
                if not getattr(self, "_vpcr_warned", False):
                    self._vpcr_warned = True
                    print("⚠⚠ [vpc-running] 拿不到 renderer 的 V/C 累加（trim_running_vc 沒開？）=> 不會生效", flush=True)
                return None
            if nv < int(getattr(cfg, "vpc_min_views", 100)):
                return None
            Vf, Cf = V.float(), C.float()
            if Vf.shape[0] < n:
                Vf = torch.cat([Vf, Vf.new_zeros(n - Vf.shape[0])]); Cf = torch.cat([Cf, Cf.new_zeros(n - Cf.shape[0])])
            seen = Cf > 0
            ns = int(seen.sum())
            k = min(int(n * cfg.vpc_prune_frac), ns)
            if k <= 0:
                return None
            vc = Vf[seen] / Cf[seen]
            thresh = torch.kthvalue(vc, k).values
            mask = torch.zeros(n, dtype=torch.bool, device=Vf.device)
            mask[seen] = vc <= thresh
            if V.shape[0] == n:          # 搬走的顆粒換了位置 => 清掉累加值（C = 0 => 這一輪剪枝不判它）
                V[mask] = 0
                C[mask] = 0
            if not getattr(self, "_vpcr_announced", False) or global_step % 3000 == 0:
                print(f"[vpc-running] {'✅ 首次觸發 ' if not getattr(self, '_vpcr_announced', False) else ''}step {global_step}："
                      f"窗口 {nv} 視角、有被看到 {ns:,}／{n:,}，搬走 V/C 最低 {int(mask.sum()):,} 顆（門檻 {float(thresh):.3g}）", flush=True)
                self._vpcr_announced = True
            return mask
        # CHEAP GUARD FIRST: cost comes from the live radii window (this runs before
        # screen_size_prune clears it). No snapshot — a snapshot goes stale the moment
        # add_new_gs appends points.
        radii = self._max_radii2D
        if radii is None or radii.shape[0] != n:
            return None
        # Value estimate: expensive (one transmittance pass over sampled views), so refresh
        # only on `vpc_interval`. Between refreshes, keep the cached value valid across
        # topology changes instead of forcing a re-measure: add_new_gs APPENDS (existing
        # indices stable) and relocate_gs moves dead points in place, so we pad new points
        # with the median (neutral -> a fresh point isn't condemned before it's measured).
        # The old `shape != n -> re-measure` guard fired at EVERY densify event (N grows 5%
        # each time), which made vpc_interval a no-op and dominated step time.
        need_refresh = self._vpc_contrib is None or (global_step - self._vpc_step) >= cfg.vpc_interval
        if not need_refresh and self._vpc_contrib.shape[0] != n:
            cur = self._vpc_contrib
            if cur.shape[0] < n:                       # padded for appended points
                pad = cur.median().expand(n - cur.shape[0])
                self._vpc_contrib = torch.cat([cur, pad])
            else:                                       # pruned elsewhere -> must re-measure
                need_refresh = True
        if need_refresh:
            t0 = time.time()
            contrib = self._measure_multiview_contribution(gaussian_model)
            if contrib is None:
                return None
            self._vpc_contrib, self._vpc_step = contrib, global_step
            print(f"[value-per-cost] step {global_step}: value refreshed in {time.time()-t0:.1f}s")
        if self.config.exact_tile_cost and self._max_tiles2D is not None \
                and self._max_tiles2D.shape[0] == n:
            cost = self._max_tiles2D.float().clamp_min(1.0)       # 精確：就是 tile 數本身
        else:
            cost = radii.float().clamp_min(1.0) ** 2              # ∝ tile footprint（代理）
        vpc = self._vpc_contrib / cost
        k = int(n * cfg.vpc_prune_frac)
        if k <= 0:
            return None
        thresh = torch.kthvalue(vpc, k).values
        return vpc <= thresh

    def _measure_multiview_contribution(self, gaussian_model):
        """One transmittance-only pass over the training cameras -> per-Gaussian value."""
        ref = getattr(self, "_pl_ref", None)
        pl = ref() if ref is not None else None
        if pl is None:
            return None
        renderer = pl.renderer
        if not hasattr(renderer, "forward"):
            return None
        cameras = pl.trainer.datamodule.dataparser_outputs.train_set.cameras
        device = gaussian_model.get_xyz.device
        bg = pl._fixed_background_color().to(device)
        acc = torch.zeros(gaussian_model.n_gaussians, device=device)
        stride = max(1, len(cameras) // 24)               # subsample views for speed
        used = 0
        with torch.no_grad():
            for i in range(0, len(cameras), stride):
                trans = renderer(cameras[i].to_device(device), gaussian_model,
                                 bg_color=bg, record_transmittance=True)
                if not torch.is_tensor(trans) or trans.shape[0] != acc.shape[0]:
                    return None
                acc += trans
                used += 1
        return acc / max(used, 1)

    def _current_min_opacity(self, step: int) -> float:
        cfg = self.config
        if cfg.min_opacity_final <= 0:
            return cfg.min_opacity
        t0 = cfg.min_opacity_anneal_start_iter if cfg.min_opacity_anneal_start_iter >= 0 else cfg.densify_from_iter
        t1 = cfg.min_opacity_anneal_end_iter
        frac = min(max((step - t0) / max(t1 - t0, 1), 0.0), 1.0)
        return cfg.min_opacity * (cfg.min_opacity_final / cfg.min_opacity) ** frac

    TILE_PX = 16

    def _update_load(self, outputs: dict) -> None:
        """每步累積**這個視角**的 binning 負載 `Load = Σ_i (2r_i/16)^2`，並保留區間內的最大值。

        這就是 `tools/cost_budget_probe.py` 量的 `B = max_view Load`，只是改成線上量：
        每步只渲染一台相機，所以逐步取 max 就是「已見視角中的最壞視角」。
        成本 = 每步一個 O(N) 的 sum，相對每步 460ms 可忽略。

        為什麼要這個而不是沿用 `_max_radii2D`（§11.60）：`_max_radii2D` 是**逐顆跨視角取 max**
        的半徑，把它加總得到的是「每顆都用自己最壞視角」的上界，比任何真實單一視角都大，
        與探針量到的 B 不是同一個量。預算若用錯的量標定，實驗就白跑。

        ⚠ 光柵器的 `radii` 與探針的 `3*fx*s/z*stretch` 未必逐位元相同（兩者都是 3-sigma
        意義下的螢幕半徑，但實作路徑不同）⇒ **不可直接把探針的 23.1M 當預算**，
        要先用 `cost_budget_report` 跑一次短標定讀出線上值。
        """
        radii = outputs.get("radii", None)
        if radii is None:
            return
        r = radii.float()
        vis = r > 0
        if not bool(vis.any()):
            return
        load_proxy = float(((2.0 * r[vis] / self.TILE_PX) ** 2).sum())
        load = load_proxy
        if not self.config.exact_tile_cost:
            # ★★ 2026-09-22 守衛：`exact_conic_aabb` 開啟後，`radii` 被**刻意凍結**成線性化的
            #   對稱半徑（保護 screen_size_prune / vpc / cost_aware_densify 的尺寸語意），
            #   於是代理 `Σ(2r/16)^2` 與真實 tile 數**脫鉤**：實測比值從 1.07~1.28 跳到 2.23~2.27。
            #   後果：b13 的 max 代理說「貴兩倍」而精確說「便宜 44%」=> 結論**方向相反**。
            #   ⇒ 這裡直接用**實測比值**偵測（不看旗標，因為控制器看不到 renderer 的設定），
            #     比值過大就大聲說出來。門檻 1.8 取在兩個 regime 之間。
            _t = outputs.get("tiles", None)
            if _t is not None and not getattr(self, "_proxy_decoupled_warned", False):
                _ex = float(_t.double().sum())
                if _ex > 0 and load_proxy / _ex > 1.8:
                    self._proxy_decoupled_warned = True
                    print(f"⚠⚠ [cost-proxy] **代理成本已與真實盒子脫鉤**："
                          f"Σ(2r/16)^2={load_proxy:,.0f} 是精確 tile 數 {_ex:,.0f} 的 "
                          f"{load_proxy / _ex:.2f} 倍（正常約 1.1~1.3）。"
                          f"多半是 `exact_conic_aabb` 開著而 `exact_tile_cost` 沒開。"
                          f"⇒ cost_budget / vpc / cost_aware_densify 的標定會錯約這個倍數，"
                          f"請改開 `exact_tile_cost`（見 紀錄/實驗分析/04_外接盒與binning成本.md）", flush=True)
        if self.config.exact_tile_cost:
            tiles = outputs.get("tiles", None)
            if tiles is None:
                if not getattr(self, "_warned_no_tiles", False):
                    self._warned_no_tiles = True
                    print("⚠⚠ [exact-tile-cost] 設了 exact_tile_cost 但光柵器沒回傳 `tiles` "
                          "=> **退回 radii^2 代理**（請重編光柵器；2026-09-21 起才有這個輸出）")
            else:
                load = float(tiles.double().sum())
                if not getattr(self, "_told_tile_units", False):
                    self._told_tile_units = True
                    print(f"[exact-tile-cost] ✅ 首次生效：本視角 精確 Load={load:,.0f} "
                          f"vs 代理={load_proxy:,.0f}（代理是 {load_proxy / max(load, 1):.3f} 倍）"
                          f" ⇒ **cost_budget 的單位已改變，先前標定的數值要除以這個比值重算**")
        if load > getattr(self, "_load_max", 0.0):
            self._load_max = load
        # 報告用的累積（2026-09-14）：平均需要 sum/count；不碰閘門的 `_load_max`
        self._rep_sum = getattr(self, "_rep_sum", 0.0) + load
        self._rep_cnt = getattr(self, "_rep_cnt", 0) + 1
        # 另一單位（精確在用就記代理、反之亦然）=> 每個報告區間都能讀出換算比值
        _alt = load_proxy if load != load_proxy else 0.0
        self._rep_sum_alt = getattr(self, "_rep_sum_alt", 0.0) + _alt
        if load > getattr(self, "_rep_max", 0.0):
            self._rep_max = load
        # 閘門用的平均（2026-09-14）：與報告視窗分開，由 add_new_gs 在每個 densify 事件歸零
        self._gate_sum = getattr(self, "_gate_sum", 0.0) + load
        self._gate_cnt = getattr(self, "_gate_cnt", 0) + 1

    def _update_max_radii(self, outputs: dict, gaussian_model) -> None:
        radii = outputs.get("radii", None)
        if radii is None:
            return
        n = gaussian_model.n_gaussians
        if radii.shape[0] != n:
            return
        if self._max_radii2D is None or self._max_radii2D.shape[0] != n or self._max_radii2D.device != radii.device:
            self._max_radii2D = torch.zeros_like(radii)
        self._max_radii2D = torch.maximum(self._max_radii2D, radii)
        # ★ 2026-09-21：同樣窗口語意（逐顆跨視角取 max）的**精確** binning 成本。
        #   ⚠ 窗口語意本身是既有的設計債：DAR 當初刻意改用解析投影，理由就是
        #     「逐顆跨視角取 max 再加總，比任何真實單一視角都大」。換成 tiles 不會修好那件事，
        #     只是把「每一項」量準；窗口要不要改是**另一個**決定。
        if self.config.exact_tile_cost:
            tiles = outputs.get("tiles", None)
            if tiles is not None and tiles.shape[0] == n:
                if self._max_tiles2D is None or self._max_tiles2D.shape[0] != n \
                        or self._max_tiles2D.device != tiles.device:
                    self._max_tiles2D = torch.zeros_like(tiles)
                self._max_tiles2D = torch.maximum(self._max_tiles2D, tiles)

    def _prune_points(self, mask, gaussian_model, optimizers) -> None:
        # The Trim2DGS renderer (sep_depth_trim_2dgs_renderer.py) trims surfels mid-training
        # and calls this to remove them. MCMC keeps no per-Gaussian state buffers (only the
        # binoms table), so unlike Vanilla/RTGStable we just prune the model properties.
        # `mask`: True = prune.
        # ★ 11-17 規格 6：海面層標記是按起點的列對齊的；第 1 步的起始 trim（renderer.before_training_step）
        #   比 after_backward 早 => 在第一次剪枝前就要建好，否則列數對不上（冒煙測試：起始 trim 剪掉 1 顆 => 中止）
        if (str(getattr(self.config, "sea_layer_file", "") or "") or bool(getattr(self.config, "sea_noparent", False))
                or float(getattr(self.config, "sea_floater_h", -1.0) or -1.0) > 0) \
                and not getattr(self, "_sea_ready", False):
            self._sea_setup(gaussian_model)
        _am = self._anchor_mask(mask.shape[0])
        if _am is not None and bool((mask & _am).any()):              # ★ 2026-11-05 SfM 錨點不給 trim 剪（11-17 起含海面層）
            if not getattr(self, "_anchor_prune_announced", False):
                self._anchor_prune_announced = True
                print(f"[sfm-lock] ✅ 首次觸發：本次剪枝 {int(mask.sum()):,} 顆中 {int((mask & _am).sum()):,} 顆是錨點／海面層 => 保留", flush=True)
            mask = mask & ~_am
        self._anchor_fate(mask, getattr(self, "_prune_reason", None) or "trim 剪掉")   # 追蹤模式：記下被剪的錨點
        valid = ~mask
        gaussian_model.properties = Utils.prune_properties(valid, gaussian_model, optimizers)
        for _k in self._PER_PARTICLE:                                  # 出生步數、遮擋計數跟著剪
            _t = getattr(self, _k, None)
            if _t is not None:
                setattr(self, _k, _t[valid] if _t.shape[0] == valid.shape[0] else None)
        # ★ 2026-10-16 逐顆的 trim 替代狀態（訓練中累加的 V／C、軟投影的 λ 與支撐外遮罩；renderer 掛在模型上）跟著剪
        _st = getattr(gaussian_model, "_trim_state", None)
        if _st:
            for _k in list(_st.keys()):
                if torch.is_tensor(_st[_k]) and _st[_k].shape[0] == valid.shape[0]:
                    _st[_k] = _st[_k][valid]

    def compute_relocation(self, opacity_old, scale_old, N) -> Tuple[torch.Tensor, torch.Tensor]:
        # gsplat compute_relocation requires scales [N, 3]; pad 2D surfel scale with a zero
        # 3rd component and truncate the result. coeff depends only on opacity, so this is
        # exact for the real components.
        d = scale_old.shape[-1]
        if d < 3:
            pad = torch.zeros((scale_old.shape[0], 3 - d), dtype=scale_old.dtype, device=scale_old.device)
            scale_old = torch.cat([scale_old, pad], dim=-1)
        # ★ 2026-10-24 BUG 修正：父代 o 恰好 1.0（float32 的 sigmoid 在 x>~16.6 飽和）時 new_opacity=1 不衰減，
        #   Eq.9 分母的交錯二項式和在 float32 下相消 => lab GPU 實測係數 n31 0.248（應 ≈0.51）、n35 −0.051、n40 −3e-4
        #   => log 成 NaN scale（10-22 遮罩全場景 b1 有 15,234 顆，opacity 1.0 永不死、還會當父代把 NaN 複製出去）。
        #   夾到 1−eps 後全部 n 正常；o<1−eps 的父代逐位元不變。
        _top = 1.0 - torch.finfo(torch.float32).eps
        _sat = opacity_old > _top
        if bool(_sat.any()):
            opacity_old = opacity_old.clamp(max=_top)
            self._reloc_sat_calls = getattr(self, "_reloc_sat_calls", 0) + 1
            if self._reloc_sat_calls == 1 or self._reloc_sat_calls % 50 == 0:
                print(f"[mcmc-reloc] ✅ 父代 o=1.0 夾到 1−eps：{int(_sat.sum()):,} 顆，其中 n>=31（修正前會算錯／NaN）"
                      f"{int((_sat & (N >= 31)).sum()):,} 顆（第 {self._reloc_sat_calls} 次）", flush=True)
        new_opacity, new_scaling = compute_relocation(opacity_old, scale_old, N, self.binoms)
        return new_opacity, new_scaling[:, :d]

    def _get_new_params(self, gaussian_model, idxs, ratio) -> Dict[str, torch.Tensor]:
        self._last_parent_idx = idxs                    # ★ 11-06 sfm_vis_noup_inherit：relocate／add 的新顆粒 i 是 idxs[i] 的副本
        # Same as the parent but `new_scaling` is already the surfel's scale dim (2), so we
        # drop the parent's `.reshape(-1, 3)`.
        new_opacity, new_scaling = self.compute_relocation(
            opacity_old=gaussian_model.get_opacities()[idxs, 0],
            scale_old=gaussian_model.get_scales()[idxs],
            N=ratio[idxs, 0] + 1,
        )
        new_opacity = torch.clamp(new_opacity.unsqueeze(-1), max=1.0 - torch.finfo(torch.float32).eps, min=0.005)

        # RTG-SLAM 式的透明修正層：父代是「高誤差 + 高不透明」時，新粒子不走 Eq.9 的分裂，
        # 直接給一個固定的低 opacity（見 `transparent_corrector` 的 docstring / §11.9）。
        tc = self.config.transparent_corrector
        if tc > 0 and self._err_score is not None and self._err_score.shape[0] == gaussian_model.n_gaussians:
            with torch.no_grad():
                o_par = gaussian_model.get_opacities()[idxs, 0]
                e_par = self._err_score[idxs]
                cand = o_par > self.config.transparent_corrector_min_opacity
                n_cand = int(cand.sum())
                if n_cand > 0:
                    k = max(1, int(round(self.config.transparent_corrector_err_frac * n_cand)))
                    thr = torch.topk(e_par[cand], k).values[-1]
                    hit = cand & (e_par >= thr)
                    n_hit = int(hit.sum())
                    if n_hit > 0:
                        new_opacity[hit, 0] = tc
                        self._tc_last = (n_hit, n_cand)

        new_opacity = gaussian_model.opacity_inverse_activation(new_opacity)
        new_scaling = gaussian_model.scale_inverse_activation(new_scaling)

        new_params = {"opacities": new_opacity, "scales": new_scaling}
        for attr_name, value in gaussian_model.properties.items():
            if attr_name not in new_params:
                new_params[attr_name] = value[idxs]
        return new_params

    def _add_xyz_noise(self, outputs: dict, batch, gaussian_model, global_step: int, pl_module: LightningModule) -> None:
        if getattr(pl_module, "is_final_step", False) is True:
            return

        with torch.no_grad():
            _eps = getattr(self.config, "noise_gate_eps", 0.0)
            # ★ 2026-11-21 noise_math（#4＋#5）：原始參數門檻＋兩個切向量的同分布寫法（見 config docstring）
            if bool(getattr(self.config, "noise_math", False)) and _eps > 0 \
                    and getattr(getattr(gaussian_model, "opacity_activation", None), "__name__", "") == "opacity_activation" \
                    and getattr(getattr(gaussian_model, "scale_activation", None), "__name__", "") == "scale_activation":
                _tau = getattr(self, "_noise_tau_raw", None)
                if _tau is None or getattr(self, "_noise_tau_eps", None) != _eps:
                    _to = 0.005 - math.log(_eps / (1 - _eps)) / 100.0
                    _tau = self._noise_tau_raw = math.log(_to / (1 - _to)); self._noise_tau_eps = _eps
                    print(f"[noise-math] ✅ 首次觸發：閘門 o < {_to:.5f} <=> 原始參數 < {_tau:.5f}；雜訊＝s1² v1 t1 + s2² v2 t2（與 R(S²⊙Rᵀv) 同分布）", flush=True)
                _xr = gaussian_model.gaussians["opacities"].reshape(-1)
                _sel = torch.nonzero(_xr < _tau, as_tuple=True)[0]
                if _sel.numel() == 0:
                    return
                xyz_lr = -1
                for opt in pl_module.gaussian_optimizers:
                    for param_group in opt.param_groups:
                        if param_group["name"] == "means":
                            xyz_lr = param_group["lr"]
                    if xyz_lr >= 0:
                        break
                assert xyz_lr >= 0
                _q = torch.nn.functional.normalize(gaussian_model.gaussians["rotations"][_sel], dim=-1)
                _w, _a, _b, _c = _q.unbind(-1)
                _t1 = torch.stack([1 - 2 * (_b * _b + _c * _c), 2 * (_a * _b + _w * _c), 2 * (_a * _c - _w * _b)], -1)   # R 的第 1 欄（同 CUDA quat_to_rotmat）
                _t2 = torch.stack([2 * (_a * _b - _w * _c), 1 - 2 * (_a * _a + _c * _c), 2 * (_b * _c + _w * _a)], -1)   # 第 2 欄
                _s2 = torch.exp(2 * gaussian_model.gaussians["scales"][_sel])                                            # s^2（尺度 = exp(raw)）
                _g = (self.op_sigmoid(1 - torch.sigmoid(_xr[_sel])) * (self.config.noise_lr * xyz_lr))[:, None]
                _v = torch.randn((_sel.shape[0], 2), dtype=_s2.dtype, device=_s2.device)
                gaussian_model.means.index_add_(0, _sel, _g * (_v[:, :1] * _s2[:, :1] * _t1 + _v[:, 1:] * _s2[:, 1:] * _t2))
                return
            # ★ 稀疏化（noise_gate_eps）：gate 對高 opacity 粒子本來就 ~0，
            #   先選出真正會動的那些，後面所有 O(N) 的工作都只對它們做。
            _sel = None
            if _eps > 0:
                _g_all = self.op_sigmoid(1.0 - gaussian_model.get_opacities()).squeeze(-1)
                _sel = torch.nonzero(_g_all > _eps, as_tuple=True)[0]
                if _sel.numel() == 0:
                    return

            # Pad the 2D surfel scale with a zero normal component so the 3D covariance has
            # zero normal variance -> noise stays in the tangent plane (no off-surface drift).
            scales = gaussian_model.get_scales()
            d = scales.shape[-1]
            if d < 3:
                pad = torch.zeros((scales.shape[0], 3 - d), dtype=scales.dtype, device=scales.device)
                scales = torch.cat([scales, pad], dim=-1)

            _fast = getattr(self.config, "fast_noise", False)
            _q = gaussian_model.get_rotations()
            if _sel is not None:
                _q = _q[_sel]                       # ★ N x 3 x 3 只對會動的那些建
            if not _fast:
                cov_3d = compute_cov_3d(
                    scales=scales[_sel] if _sel is not None else scales,
                    scale_modifier=1.,
                    quaternions=_q,
                )
            else:
                from internal.utils.gaussian_projection import build_rotation_matrix
                _R = build_rotation_matrix(_q)
                cov_3d = None      # 走等價路徑，不 materialize（見 fast_noise docstring）

            xyz_lr = -1
            for opt in pl_module.gaussian_optimizers:
                for param_group in opt.param_groups:
                    if param_group["name"] == "means":
                        xyz_lr = param_group["lr"]
                if xyz_lr >= 0:
                    break
            assert xyz_lr >= 0

            _o = gaussian_model.get_opacities()
            if _sel is not None:
                _o = _o[_sel]
                scales = scales[_sel]
            noise = torch.randn((_o.shape[0], 3), dtype=scales.dtype, device=scales.device) \
                * self.op_sigmoid(1 - _o) * self.config.noise_lr * xyz_lr
            if cov_3d is not None:
                noise = torch.bmm(cov_3d, noise.unsqueeze(-1)).squeeze(-1)
            else:
                # R (s^2 * (R^T v))：與上面 `cov @ v` 數學等價，省掉 N x 3 x 3 的建構
                noise = torch.bmm(_R.transpose(1, 2), noise.unsqueeze(-1)).squeeze(-1)
                noise = noise * (scales ** 2)
                noise = torch.bmm(_R, noise.unsqueeze(-1)).squeeze(-1)
            if _sel is None:
                gaussian_model.means.add_(noise)
            else:
                gaussian_model.means.index_add_(0, _sel, noise)
