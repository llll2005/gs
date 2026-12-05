"""
CityGSV2 metrics + MCMC's two L1 regularizers (opacity_reg, scale_reg).

3DGS-MCMC adds `opacity_reg * |opacity| + scale_reg * |scale|` to the loss (train.py).
In this framework losses live in the metric, so we add them here. Per the code-grounded
mapping in 紀錄/主線_Gaussian效率.md §3, these two L1 terms replace the two pruning
mechanisms MCMC removes: opacity_reg ↔ opacity-prune (<0.005, feeds MCMC's dead_mask),
scale_reg ↔ size-prune (keeps surfels small).

Immune moat (protects the alpha=0.99 depth-init prior): opacity_reg is applied ONLY to
Gaussians whose CURRENT opacity is below `immune_opacity_threshold`. High-opacity surfels
(load-bearing, incl. the depth-init alpha=0.99 ones) are exempt, so the sparsity pressure
only pushes UNCERTAIN surfels toward death (where MCMC recycles them) without dragging down
decided geometry. This protects by current state, not origin — no per-Gaussian buffer needed,
and a depth-init surfel that legitimately decayed is not immune forever. scale_reg is uniform.
"""

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

from .citygsv2_metrics import CityGSV2Metrics, CityGSV2MetricsModule


class _FusedPerGaussianReg(torch.autograd.Function):
    """★ 2026-11-21 純數學化簡 #3＋#6＋#7（紀錄/實驗分析/39；微基準 tools/probe/fused_reg_bench_1121.py）：逐顆的熵與尺度正則一次算完。
    輸入原始參數 x（opacity logit，[N]）、s（log 尺度，[N, 2]）、權重 w（畫面內＝1，[N]）、熵遮罩 m（[N]，含方向／閘門）。
      H = Σ m·H(σ(x)) / Σw，H(σ(x)) = softplus(x) − x·σ(x)（與 −o ln o − (1−o) ln(1−o) 數學相同、不需夾值與兩個 log）
      S = Σ w·exp(s) / (2 Σw)（exp > 0 => 原本的 .abs() 多餘）
    梯度：dH/dx = −x·σ(1−σ)·m/Σw、dS/ds = exp(s)·w/(2Σw)。與原寫法差在：熵原本夾在 [1e-6, 1−1e-6]（|x| > 13.8 時梯度 0），這裡 ≤ 1.4e-5（可忽略）。"""
    @staticmethod
    def forward(ctx, x, s, w, m, ent_on: bool):
        wsum = w.sum().clamp_min(1.0)
        sc = torch.exp(s)
        S = (sc * w[:, None]).sum() / (wsum * s.shape[1])
        if ent_on:
            o = torch.sigmoid(x)
            H = ((torch.nn.functional.softplus(x) - x * o) * m).sum() / wsum
        else:
            o = None
            H = torch.zeros((), dtype=x.dtype, device=x.device)
        ctx.save_for_backward(x, sc, w, m, wsum, *( (o,) if o is not None else () ))
        ctx.ent_on = ent_on
        return H, S

    @staticmethod
    def backward(ctx, gH, gS):
        if ctx.ent_on:
            x, sc, w, m, wsum, o = ctx.saved_tensors
            gx = (gH / wsum) * (-x * o * (1 - o)) * m
        else:
            x, sc, w, m, wsum = ctx.saved_tensors
            gx = None
        gs = (gS / (wsum * sc.shape[1])) * sc * w[:, None]
        return gx, gs, None, None, None


def see_through_loss(alpha, surf_depth, inv_gt, A, margin: float, w_hole: float = 1.0, w_deep: float = 1.0):
    """單側「不能看穿表面」（10-31）。A＝第一表面在本塊的像素（塊外遮罩 1）；inv_gt＝單目逆深度（已縮放到場景單位，<=0＝無效）。
    回傳 (loss, 統計)：loss＝[w_hole·Σ_A (1−α) ＋ w_deep·Σ_{A, α>0.5, 有效} relu(1/(1+margin) − z_gt/z_render)] / |A|。
    比單目淺（z_render < z_gt）時第二項是 0 => 只懲罰「看穿到更深處」與「沒蓋滿」。
    w_hole／w_deep（11-02）：拆開兩項看 b12 低角度透空是哪一項造成的；統計照常兩項都算。"""
    a = alpha.reshape(alpha.shape[-2:])
    z = surf_depth.reshape(surf_depth.shape[-2:])
    g = inv_gt.reshape(inv_gt.shape[-2:]).to(z.dtype)
    if g.shape != z.shape:
        g = torch.nn.functional.interpolate(g[None, None], size=z.shape, mode="nearest")[0, 0]
    A = A.reshape(A.shape[-2:])
    if A.shape != z.shape:
        A = torch.nn.functional.interpolate(A[None, None].float(), size=z.shape, mode="nearest")[0, 0] > 0.5
    nA = A.sum().clamp_min(1)
    hole = (1 - a) * A
    valid = A & (g > 1e-6) & (a.detach() > 0.5)
    r = (g * z.clamp_min(1e-4))                       # = z_render / z_gt（g＝1/z_gt）
    deeper = torch.relu(1.0 / (1.0 + margin) - 1.0 / r.clamp_min(1e-6)) * valid
    loss = (w_hole * hole.sum() + w_deep * deeper.sum()) / nA
    with torch.no_grad():
        st = {"A": float(A.float().mean()), "holes": float(((a < 0.5) & A).sum() / nA),
              "deeper": float(((r > 1.0 + margin) & valid).sum() / nA)}
    return loss, st


def vis_gate_off(VS, VW, tau: float, under=None, need_under: bool = False):
    """熵閘門外（bool [N]）：上一窗口看得到的比例 VS < tau（VW＝0＝沒快照，不算）。
    need_under（11-09）：另要求 v4 地下票 under [N]（uint8／bool）；under 沒有或長度對不上 => 一顆都不進閘門外（寧可不作用也不錯配）。"""
    off = (VW > 0) & (VS < tau)
    if need_under:
        if under is None or under.shape[0] != off.shape[0]:
            return torch.zeros_like(off)
        off = off & (under.to(off.device) > 0)
    return off


@dataclass
class MCMCCityGSV2Metrics(CityGSV2Metrics):
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    scale_reg_res_pow: float = 0.0
    """★ 11-28 使用者「階段式訓練：低解析度時把壓小面元的機制調低」：> 0 時尺度正則乘上（訓練解析度倍率）^此值
    （排程的 _res_now；幾何步半解析度不算）。2 => 0.35 倍時 x0.12、0.5 倍 x0.25、0.75 倍 x0.56、全解析度 x1。0＝原行為。"""
    immune_opacity_threshold: float = 0.9
    """Opacity above this -> exempt from opacity_reg (covers alpha=0.99 depth-init)."""

    opacity_reg_until_iter: int = -1
    """>=0 時，`step >= 此值` 之後把 `opacity_reg` 設為 0（`scale_reg` 不動）。

    動機（§11.61 + §11.62）：MCMC 的回收路徑在 `densify_until_iter` 之後 early-return
    （`mcmc_2dgs_density_controller.py:487`），**opacity L1 卻繼續壓 30,000 步**
    ⇒ 判死比例 3.77% -> 15.03%，而死掉的沒有任何機制回收。

    ⚠ **刻意不是 `freeze_opacity_after_densify`**（把 opacity 的梯度整個歸零）。
    收割期實測在做**兩極化**而非普遍衰減：`o` 中位 0.1083 -> 0.1539（**升**）、
    `o>0.5` 佔比 9.12% -> 23.22%（**翻倍**）、中間帶 22.26% -> 8.99%（排乾）。
    那個往「確信」的遷移很可能正是收割期 +1 dB 的來源 ⇒ 凍結全部梯度會把它一起關掉。
    本旗標只移除**固定的下壓力（L1）**，光度梯度對 opacity 的學習照常 ⇒ 兩極化保留。
    """

    fused_reg: bool = False
    """★ 2026-11-21 純數學化簡 #3＋#6＋#7＋#8（紀錄/實驗分析/39）：逐顆的熵與尺度正則融合成一個自訂 autograd（熵用 softplus 閉式、尺度不 abs）、
    權重 0 的 opacity L1 不算、塊外遮罩合成改 where（值與梯度逐位元相同）。本機微基準（150 萬顆、900x1600）每步 forward＋backward 5.67 -> 3.61 ms。
    只在 opacity L1 權重 0 且模型沒有預先啟用時走融合路徑，其他情況照舊。預設關。"""
    reg_visible_only: bool = False
    """★ 11-18（使用者「讓它可以猜資訊不足的部分」）：逐顆正則（opacity L1、scale、二元熵）只算這一步畫面內的顆粒（visibility_filter），對畫面內取平均。
    原本每一步對全部 N 顆取平均 => 光度證據只在顆粒被看到的那幾步出現、正則卻每步都在 => 只被 k/N 張看到的顆粒（塔頂、邊界斜看）正則相對強了 N/k 倍、少數視角的證據被壓掉。
    改成畫面內取平均後，被看到比例 p 的顆粒平均每步正則強度＝p／(平均可見比例) x 原本 => 常被看到的不變、少被看到的跟證據同比例減弱。False＝逐位元不變。"""
    opacity_entropy_reg: float = 0.0
    """>0 時加上 opacity 的**二元熵**正則 H(o) = -o ln o - (1-o) ln(1-o)（對全部顆粒取平均），
    把 o 往 0 或 1 推（兩極化）。2026-10-01 使用者提的構想：兩極化後靠近 0 的會被 trim／MCMC 回收 ⇒
    顆數可降、每個 tile 的前幾名貢獻更集中。⚠ 不是「整體變高」：那個方向已有反證（收割期關 L1 => 四項全輸）。
    梯度 dH/do = ln((1-o)/o)：o=0.5 為 0、o=0.1 約 2.2 ⇒ 權重與 opacity_reg 同量級（0.002）時，極端處約 L1 的 2 倍。"""
    opacity_entropy_from_iter: int = 0
    """從這一步開始加熵正則（要在 densify_until 之前才會被回收機制吃到）。"""
    opacity_entropy_side: str = "both"
    """"both"＝原版（o<0.5 往 0、o>0.5 往 1）；"down"＝只對 o<0.5 的顆粒加（只往 0 推，o>0.5 的不受力）。
    ★ 2026-10-23（記憶 mask_fullscene_regression_1023）：遮罩臂 2.5M 在水面上方長出 opacity≈1 的冗餘層，關熵（或放回 L1）就消失，
    但關熵會失去它省的 Load（`13`：−12～−23%）。假說：省 Load 的是「往 0 推 => MCMC 早回收」那一半，
    冗餘層是「往 1 推」那一半把光度梯度弱的多餘顆粒鎖成不透明 => 只留往下那一半。"""
    opacity_entropy_both_from_iter: int = -1
    """>=0 時，`opacity_entropy_side=down` 只用到這一步，之後改回雙向（-1＝一直單向）。
    ★ 2026-10-23：down 在 b0 換塊 +0.017（現行 −0.169）但 opacity 中位 0.64、訓練 +16%（1730 → 2000 s）；
    假說：冗餘層在增生期形成 => 增生結束後恢復往 1 推，後半段重新兩極化、拿回速度。
    ★ 10-24 結果：10k 切回 => 換塊 +0.008、盒內 o>0.9 回到 75%、沒有中層，但純訓練仍 +14%（前 10k 就慢 12%）；15k 切回只回到 51%。"""
    opacity_entropy_both_reg: float = -1.0
    """>=0 時，`opacity_entropy_both_from_iter` 切回雙向之後改用這個權重（-1＝沿用 `opacity_entropy_reg`）。
    ★ 2026-10-24：10k 切回在 0.002 下兩極化不夠快（訓練後段仍比現行慢 12～19%）=> 測切回後加大權重。"""

    opacity_entropy_round2_from: int = 0
    """★ 2026-11-12 規格 4 §1 兩輪流程的第二輪（>0＝S1；0＝關，逐位元不變）：這一步起二元熵**只往 0 推**、權重改成 opacity_entropy_round2_reg，不往 1 推
    （讓表面上長半透明顆粒補細節）。第一輪的加強（雙向段提早、權重 x2）用既有的 opacity_entropy_* 設定（task 腳本給）。"""
    opacity_entropy_round2_reg: float = -1.0
    """第二輪的熵權重；-1＝沿用 opacity_entropy_reg、0＝第二輪熵全關（r2ent0）。"""

    exposure_comp: bool = False
    """★ 2026-10-15 使用者同意（研究總覽 §3.4、§11）：逐影像曝光補償。MatrixCity GT 有逐幀曝光不一致（場景越暗越被提亮，
    log-log 斜率約 −0.5），靜態 3D 模型表達不了 => 每張訓練影像學一個 log 增益 la_k 與偏移 b_k，**只在算訓練光度 loss 時**
    把渲染換成 `exp(la_k − mean(la))·render + (b_k − mean(b))`（減平均＝固定尺度：每塊 log 增益平均 0、偏移平均 0，
    否則增益與模型整體亮度可以互相抵換）。渲染本身、trim、absgrad、驗證的原始 psnr 都不受影響。
    出處：🟨 逐影像外觀／曝光補償是已知做法（NeRF-W 類 appearance embedding、各種 exposure compensation）；這裡只用 2 個純量。
    評測：新視角不知道曝光 => 驗證時另記 `psnr_ex`＝用全域曲線 `la ≈ a·log(渲染亮度) + c`（從訓練影像學到的 la 與其渲染亮度擬合）
    預測增益後的 PSNR；原始 `psnr` 不變。"""
    exposure_lr: float = 1e-3
    exposure_from_iter: int = 1000
    """從這一步開始補償（先讓幾何與顏色大致定下來，避免增益吃掉早期的整體亮度誤差）。"""
    exposure_bias: bool = False
    """另學逐影像偏移 b_k（加法）。預設關：量到的現象是乘法性的（三通道同倍增益），偏移是多餘自由度，
    本機功能測試 300 步就長到 std 0.076（顏色單位），有吸收模型本身顏色誤差的風險。"""

    block_mask_b_as_c: bool = False
    """★ 2026-11-28 使用者「排」（同類方法對照）：B 區（塊外且空、要求透明）當成 C（不計分）＝只遮掉塊外、不要求塊外透明
    （Mega-NeRF／HUG 式的塊外遮罩）。在讀遮罩時就把 2 改成 0，所有用遮罩的地方一致。預設關＝原行為。"""
    block_mask_c_as: str = ""
    """★ 2026-11-30 使用者「可以排ABC的量測」：C 區（第一表面在塊外但射線之後進入本塊、深度無效、交界帶；不計分）改當 "b"（要求透明）或 "a"（照常計分）。
    在讀遮罩時就把 0 改成 2／1，所有用遮罩的地方一致。空字串＝原行為。"""
    block_mask_dir: str = ""
    """★ 2026-10-17 使用者「作」：塊外遮罩（`tools/block_mask44.py` 產的三值 PNG，以影像名命名；0=C 不計分、1=A 塊內、2=B 塊外且空）。
    動機：單塊模型 73~81% 顆粒在分區盒外、合併時全丟（研究總覽 資源表）。深度＝Depth Anything（只當前處理）。
      A 正常光度 loss
      B 目標換成**本步的背景色**（需 `--model.random_background true`）=> 模型在 B 必須透明 = 塊外生東西就扣分
      C 渲染值抄到 GT 並截斷梯度（同上游 `masked_pixels` 慣例：vanilla_metrics／spotless_metrics）=> L1 為 0、SSIM 視窗看到相同值
    出處：⬜ C 類處理沿用上游慣例；🟨 隨機背景學透明度是 NeRF／3DGS 常見技巧；依分塊三值遮罩（射線幾何判定 C）⚠ 未查證是否已有人做。"""

    plane_reg: float = 0.0
    """★ 2026-10-29 逐顆共面正則（`geom_gate.py`；使用者：法向正則併進熵的逐顆算法、減少計算）。0＝關。
    不渲染法向／深度圖：Morton 序近鄰、只算落在自己平面上的鄰居，loss＝1 - |n_i . n_j| 的加權平均。"""
    plane_from_iter: int = 1000
    plane_every: int = 10
    """每幾步重算 Morton 近鄰與全體 q（顆數一變就立刻重算）。"""
    plane_k: int = 6
    plane_sigma: float = 0.5
    """鄰居到 i 平面的距離容忍度，以 i 的面元長軸為單位。"""
    plane_radius: float = 3.0
    """鄰居距離容忍度，以 i 的面元長軸為單位（長軸下限＝全體中位，避免極小面元找不到鄰居）。"""
    plane_frac: float = 0.1
    """每步只對這個比例的顆粒算帶梯度的共面 loss（隨機抽樣）；全體 q 每 plane_every 步算一次、不帶梯度。"""
    geom_gate_tau: float = -1.0
    """>=0 時啟用共面閘門：q_i < tau（q＝與鄰居法向 |cos| 的加權平均；0.5＝平均差 60 度；且附近有共面鄰居可比）
    的顆粒不受熵的往 1 推，改加 geom_gate_down_reg x -log(1-o)。"""
    geom_gate_down_reg: float = 0.002
    vis_gate_tau: float = -1.0
    """★ 2026-11-07 熵閘門「看得到才往 1 推」（>=0 開；需要 renderer `vis_snapshot true`＋`trim_running_vc`）。
    上一個累加窗口的 VS＝V／(C·o)（覆蓋像素上平均 T·G）< tau 的顆粒進閘門外：熵不往 1 推、改加 geom_gate_down_reg x -log(1-o)，
    （density `geom_gate_sampling true` 時 MCMC 抽樣也避開它）。動機（`紀錄/實驗分析/31` §4.6）：alpha 上限 0.999 讓被擋的顆粒只剩熵在推 => 地下層鎖成不透明（+14～20%）；
    被藏的實心顆粒每顆仍有約 18 台看得到 => 按貢獻刪不掉，只能不再把「大多被擋」的推成實心、讓光度梯度自己決定。"""
    vis_gate_from_iter: int = 1000
    vis_gate_need_under: bool = False
    """★ 11-09 熵閘門只對「v4 也判地下」的顆粒生效（兩個弱訊號取交集；需要 density `sfm_vis true`）。
    熵閘門 0.002／0.005 單獨開：地下 −30／−49%，但 F1 −0.011／−0.07、低角度透空變多（真表面也被當成看不到）；
    v4 地下票單獨：會把少 SfM 的牆判地下（b1 29%）。兩者同時成立才算 => 誤判應該少很多。沒有地下票（還沒投票／新點）＝不進閘門外。"""
    """閘門外顆粒的下壓力權重；-log(1-o) 對 logit 的梯度＝o，o≈1 時仍推得動（L1 的梯度 o(1-o) 會飽和）。"""
    depth_support: bool = False
    """★ 2026-10-29 多視角深度支撐（`geom_gate.DepthSupport`）：一直在單目表面前方（浮塊）或從未貼面（地底、內部）的顆粒進閘門外。
    需要載入單目深度（dataset 的 skip_unused_depth 會看這個旗標）。"""
    depth_support_from_iter: int = 1000
    depth_support_delta_front: float = 0.05
    depth_support_delta_back: float = 0.05
    depth_support_window: int = 400
    depth_support_sfm_radius: float = 0.0
    depth_support_interval: int = 1
    """★ 2026-11-02（使用者「延後的都排」：閘門讓每塊 +8%）每 k 步才把顆粒投到當前相機累積一次；視窗長度（步）不變 => 每顆的觀測數約為 1/k。"""
    depth_support_sfm_free: bool = False
    """★ 2026-11-15（丙；使用者「把 v5 融進去、只保留一個」）True 時深度支撐閘門在「先驗深度不可靠／沒有」的顆粒改用 SfM 觀測格投票
    （同 v4／v5 的空區票：在這台相機格內最近的觀測 SfM 點前面 > 容差＝這次「在前方」；格內有 SfM＝一次觀測），其餘照舊比先驗深度。
    => 一個閘門、兩種參考；不另開 v4／v5 的抽樣壓制。只支援 depth_support_rule vote；SfM 觀測格由 density 的 sfm_vis_gate 建（要一起開）。
    依據：可靠度圖把不可靠像素設成無效，閘門在海面幾乎投不到票（11-13 量：海面只有約四成有可靠先驗）；使用者 viewer：b1 海岸外浮塊只有開 v4 的跑次沒有。"""
    depth_support_nocon: bool = False
    """★ 2026-11-15 深夜（使用者「排你說的那些」）True 時閘門另外判「完全沒有幾何約束」的顆粒：視窗內在畫面裡 >= 3 次，但從沒落在可靠先驗像素上、
    也從沒落在有 SfM 觀測的格子裡（只記錄，不改閘門的判定；SfM 觀測格由 density 的 sfm_vis_gate 建）。給 density 的 sfm_nocon_sink_px 往下沉用。
    依據：b1 海岸外那團（碼頭之間、離海面約 150 m）的顆粒 100% 沒有 SfM 證據、看得到它的 31 台相機在那裡的校正深度全被判無效。"""
    depth_support_rule: str = "mean"
    """mean＝視窗內殘差平均 < −delta_front 判「一直在前方」（原行為）；vote＝超過一半的觀測 < −delta_front（＝中位數）。
    11-02 全域共識量測（真深度配對的上限）：遠離 SfM（豁免蓋不到）誤判 平均 37.5% vs 中位 15.3%、海面 20.8% vs 5.1%。"""
    """★ 2026-11-01 >0 時：離 SfM 點 r 內（體素近似，最遠約 3.5r）的顆粒不受深度支撐判定（永遠算有支撐）；SfM 點讀 <data.path>/sparse/0/points3D.bin。
    b3 現行模型上量：r=0.03 塔頂（z 3～4）被豁免 87%、浮塊候選（o>0.2、高出 SfM 包絡 0.1）0.3%；r=0.05 => 95%／4%。
    使用者 11-01 目視 b3 超高塔頂變煙；量到深度支撐單獨就讓 z 3～4 的不透明顆粒 7.26 萬 → 1.58 萬
    （單目深度在細高塔上不可靠，塔頂被判「一直在前方」）。SfM 點是多視角三角化過的，比單目可信；海面沒有 SfM 點，浮塊照樣被判。"""
    depth_support_sfm_radius_nn: float = 0.0
    """★ 2026-11-08（使用者「不准用場景單位的門檻」）>0 時取代 depth_support_sfm_radius：r＝此倍數 × SfM 點最近鄰距離的中位數
    （Scaffold-GS 的體素取法；3DGS 的 init 尺度也是用 SfM 近鄰距離）。MatrixCity 全場最近鄰中位 0.0037（0.37 m）=> 8 ≈ 原本的 0.03。
    11-08 b3 敏感度：4 倍、16 倍都比 8 倍差（海面浮塊／地下層）=> 30k 預設改用 8（使用者同意）。"""
    depth_support_behind: bool = False
    """★ 2026-11-11 深度支撐閘門的第三種票「在表面後面一點點」（`geom_gate.DepthSupport` 的 behind；需要 depth_support true）：
    r＝(顆粒深度 − 表面深度)／表面深度 落在 (depth_support_behind_margin, depth_support_behind_max) 記一票；看過 >= 3 次且過半 => 地下層候選，
    **只影響 MCMC 抽母點**（density `geom_gate_sampling true` 那條路，與「無支撐」同一個係數 1e-3）——不關二元熵、不刪不搬（11-10～11 兩版「搬走」都掉畫質，
    `紀錄/實驗分析/31` §4.7）；SfM 豁免不套用（地下顆粒多半就在 SfM 點附近）。在表面前面的（路燈、車、陽台）一律不管。
    深度用 dataparser 給的那份（`tri` 元件＝校正深度＋可靠度過濾；不可靠像素是 0＝不算觀測）。規格 `紀錄/new_archived/規格與交接/規格_組合臂_表面起點增生限制深度上限_1111.md` §2。"""
    depth_support_behind_margin: float = 0.01
    """窄帶下緣（相對深度，無因次）：校正深度在可靠三角形內誤差中位 0.05%、|e| > 1% 7.6%（`37` §1）。"""
    depth_support_behind_max: float = 0.05
    """窄帶上緣（相對深度，無因次）：地下層約在 1.5～3%；r 再大＝這個視角是隔著別的東西（別棟樓）看過去，算有效觀測但不投 behind 票。"""
    depth_see_through_reg: float = 0.0
    """★ 2026-10-31 單側「不能看穿表面」（使用者 10-30：離開空拍視角立面透空——窗戶被學成洞，從空拍看不出來）。
    只在塊外遮罩的 A 像素（第一表面在本塊）上：(1−α)＋relu(1/(1+margin) − z_單目／z_渲染)（後者只算 α>0.5 的像素）。
    比單目深度淺不罰（不和細節拉扯）、看穿到更深處或沒蓋滿才罰。需要 block_mask_dir 與單目深度；該步渲染器走完整路徑（同 normal 每 k 步）。"""
    depth_see_through_margin: float = 0.1
    depth_see_through_interval: int = 4
    """每 k 步算一次、權重乘 k（與 lambda_normal_interval 同一套規則）。"""
    depth_see_through_from_iter: int = 1000
    depth_see_through_hole: float = 1.0
    """補洞項 Σ(1−α) 的相對權重（11-02 拆項：0＝只留「比單目深就罰」）。"""
    depth_see_through_deeper: float = 1.0
    """「比單目深 1+margin 倍就罰」那一項的相對權重（11-02 拆項：0＝只留補洞項）。"""
    depth_cap_reg: float = 0.0
    """★ 2026-11-11 逐貢獻的單側深度上限（使用者 11-11「可以改」；光柵器 CAP_OFFSET 通道，要重編）。>0 時每 depth_cap_interval 步：
    loss＝Σ_{A 像素} B(p) / |A|，B(p)＝Σ_i T_i·α_i·max(z_i／((1+margin)·z_先驗(p)) − 1, 0)——這條光線上**每一份混合貢獻**只要落在先驗表面後面
    超過 margin 就罰（依它的混合權重）。和 depth_see_through（只看中位深度）的差別：11-11 b1／b4 量到地下那幾層躲在「中位深度已經對」的貼地層後面
    從縫裡補顏色，中位深度的 loss 碰不到（地下覆蓋只 −12～13%）；把它們搬走畫質又掉（`紀錄/實驗分析/31` §4.7、`37` §3）。
    先驗＝dataparser 給的逆深度（校正深度＋可靠度過濾時，不可靠的像素是 0 => 不設上限）；只在塊外遮罩的 A 像素上。該步光柵器走完整路徑。"""
    depth_cap_margin: float = 0.01
    depth_cap_land_off: bool = False
    """★ 2026-11-29 幾何方向（使用者「把深度上限整組去除、改成讓高斯只有一層」）：拿掉陸地的逐貢獻上限（校正深度那一層），
    只留海面寬遮罩的平面上限（depth_cap_plane_dir，海面機制要保留）。False＝原行為。"""
    """上限＝先驗深度 x (1 + margin)。校正深度在可靠三角形內誤差中位 0.05%、|e| > 1% 7.6%（`37` §1）；地下層約在視線距離的 1.5～3%。"""
    depth_cap_interval: int = 8
    """每 k 步算一次、權重乘 k（與 lambda_normal_interval 同一套規則；設成同一個 k 時兩者落在同一步，完整路徑不多跑）。"""
    depth_cap_from_iter: int = 1000
    depth_cap_until_iter: int = 0
    """★ 2026-11-11 >0 時只算到這一步（不含）。11-11 b1：全程開、權重 2／8 地下覆蓋 4.46 → 1.22／0.69，但換塊 −0.22／−0.40 dB
    => 地下層是增生期長出來的，試「只在增生期壓、收割期放手讓光度精修」。0＝全程。"""
    depth_cap_grad_mode: int = 0
    """★ 2026-11-13 規格 3 §4-3「只補前面」（使用者 11-13「只補前面作」；光柵器 backward 的 g_cap_grad_mode_b，要重編）。
    0＝現狀（B 的梯度給所有貢獻：後面的經 α 變透明、經 z 往前推；前面的經 α 變不透明）。
    3＝只補前面：B 的梯度只給在上限前面的貢獻（z·icap <= 1），而且只經由 α——前面變更不透明 => 後面分到的 T 變小 => B 變小；
    落在上限後面的貢獻收不到 B 的梯度。依據：離線拆解 D1 舊底的落後權重 54～60% 在「先驗對、但前面漏光」(④)，S3 的 Vb 63～68% 來自 ④（`37` §8）。
    loss 與 forward 完全不變，只改梯度去向。"""
    depth_cap_plane_dir: str = ""
    """★ 2026-11-17 平面上限（Fable 第三輪「海面與塔頂當成平面物件」；使用者「作」）：`tools/make_plane_depth.py` 的平面外推逆深度
    （每張 <影像名>.npy float16 逆深度＋<影像名>_k.png 種類：1 立面、2 海面），在上限遮罩套完之後，補到**還沒有上限**的像素
    （產生器只放在校正深度不可靠／沒有的像素），一樣乘塊外遮罩（只留 A）、上限＝平面深度 x (1+margin)。""＝關（與之前逐位元相同）。
    前提（`tools/probe/plane_extrap_1117.py`，GT 深度）：海面區內誤差中位 0.6～1.8%、會誤罰非海面的像素約 0%；立面塔頂外推誤差中位 0.8～1.5%。"""
    depth_cap_plane_kinds: str = "sea"
    depth_cap_plane_obj: str = ""
    """★ 2026-12-05 解析海面上限（使用者「那就作吧」；`internal/utils/sea_cap_analytic.py`）：給海面物件 `sea_object_v9/block_<b>.npz`
    => 海面上限圖改成訓練時在 GPU 上直接算（同 make_sea_object.py --masks 的算式），不讀 `depth_cap_plane_dir` 的逐張檔。
    有給它時 depth_cap_plane_dir 不用給（給了也不讀）；種類固定只有海面（2）。""＝關（原行為）。"""
    sea_front_reg: float = 0.0
    """★ 2026-11-17 規格 6 §4 seafront：窄遮罩（該張影像自己的海面區 ∧ 共識平面有交點；`make_sea_object.py` 的 cap_b<b>/<影像名>_n.png）的像素上，
    渲染深度（surf_depth）比共識平面深度（同目錄 <影像名>.npy 的逆深度）淺超過 sea_front_margin 就罰：w·k·mean relu(1/(1+f) − z_render/z_平面)，
    只算塊內計分（A）、渲染 alpha > 0.5 的像素；和法向同一步（每 lambda_normal_interval 步、權重乘 k）。海面層被錨定在平面上 => 梯度只會把前面的東西往透明推。0＝關。"""
    sea_front_margin: float = 0.02
    sea_front_dir: str = ""
    """平面上限用哪幾種（逗號分隔：sea、facade）。立面的上限之前會掉分（cmflat 的理由），所以預設只開海面；立面另開臂驗。"""
    depth_cap_mask_dir: str = ""
    """★ 2026-11-12 規格 3 §3.1 上限遮罩：每張影像一個 uint8 PNG（檔名同影像），0＝這個像素不設上限（`tools/make_cap_masks.py`）。
    在 depth_cap_map 套完塊外遮罩之後再乘上去 => loss、逐顆帳（vcb）、需求地圖補貨（hfd）都跟著遮罩走。路徑＝絕對路徑或相對工作目錄。
    找不到檔 => 該張不設上限（⚠⚠ 一次、之後計數，每 2000 步印缺幾張；缺超過 1% 就是 bug）。""＝關（上限圖與之前逐位元相同）。
    為什麼（規格 3 §0 線索 1）：B 臂的抽母點計價不限朝向時多掉 −0.134／−0.082 dB、只算躺平時 ≈ 0；上限掉分 40% 在立面（`37` §3.1、§7）。"""
    normal_prior_narrow_reg: float = 0.0
    """★ 11-18（使用者「你想的都做看看」③ 的後半：少視角處加強幾何先驗；轉角凹槽／塔頂）：逐顆的單目法向先驗，只給「被看到的角度範圍窄」的面元。
    每個完整路徑步：畫面內、投影中心深度和渲染深度差 <= normal_prior_narrow_tol（相對）的面元，w＝clamp((R − r0)/(1 − r0), 0, 1)
    （R＝觀看方向集中度，density 的 sh_narrow 統計；要 sh_narrow_kappa > 0 或 sh_narrow_track），
    loss＝權重 x k x Σ w·(1 − |n_i · n_先驗(投影中心)|) / Σ w。看得清楚的面元（w＝0）完全不受影響。要 normal_prior_dir。0＝關。
    依據：全場套單目法向先驗（npri1）b2 內凹轉角斜跨 60 → 49～53%，但 F1 −.008～−.021；轉角消融（b1／b4）沒有任何單一機制造成斜跨。"""
    normal_prior_narrow_r0: float = 0.9
    normal_prior_narrow_tol: float = 0.02
    normal_prior_reg: float = 0.0
    """★ 2026-11-16 單目法向先驗（Fable H3；使用者 11-16「都做」）：完整路徑步（與 lambda_normal 同一套每 k 步、權重乘 k）加
    w·mean(1 − |cos(渲染法向, 先驗法向)|)，只算先驗遮罩內、塊外遮罩是 A、渲染 alpha > 0.5 的像素。0＝關（逐位元不變）。
    先驗＝`tools/make_mono_normals.py` 從單目深度（逐張 scale/offset）算的世界座標法向，遮罩只留「校正深度不可靠、局部平面、
    不在深度斷層、深度在本張 SfM 範圍內」的像素（預設只收立面）。依據：H3 離線檢查，塔頂校正深度不可靠的立面像素上，
    單目法向誤差中位 11～12°、70～75% < 20°（校正深度在那裡 18～22°；`tools/probe/h3_mono_normal_1116.py`）。"""
    normal_prior_dir: str = ""
    """單目法向先驗的目錄（每張影像一個 RGBA PNG：RGB＝世界法向 x127.5+127.5、A＝255 可用）。找不到檔 => 該張不算。"""
    normal_prior_from_iter: int = 0
    normal_prior_depth: float = 0.0
    """★ 2026-11-17 先驗也套在「渲染深度算出的法向」（surf_normal）上（Fable 第三輪：過渡解法；使用者「直接做」）：
    loss 變成 w·k·[mean(1 − |cos(渲染法向, 先驗)|) + normal_prior_depth · mean(1 − |cos(深度法向, 先驗)|)]，同一批像素、同一步。
    為什麼：只管渲染法向時，牆後那層也被轉正，變成和牆平行的第二層（b2 50～250 m 牆後層對齊 2～9% → 10～29%、F1 precision 掉）；
    深度法向反映「這片像素的深度是不是同一個平面」，前後兩層交錯時深度跳動、深度法向亂 => 被先驗罰 => 逼這片收斂成單一平面。
    它只保證是一個面、不保證是對的面（位置要靠平面外推）。0＝關（與只套渲染法向逐位元相同）。"""
    surf_reg: float = 0.0
    """★ 2026-11-01 鄰域平面約束（使用者 11-01：不增加計算、從 0 漸增到定值、用周遭高斯讓深度一致的表面平滑、取絕對值免得抹掉細節）。0＝關。
    不渲染：每 surf_every 步用 Morton 近鄰算每顆的鄰域平面（opacity 加權 PCA，`geom_gate.surf_planes`），只對平坦鄰域（e3/e2 < surf_flat）
    且有足夠不透明鄰居（權重和 >= surf_min_w）的顆粒施加；loss＝min(離平面距離／面內尺度, surf_tau)（截斷絕對值：超過 tau 當真結構、梯度 0）
    ＋ surf_orient ×（1 − |n_i . 平面法向|）。每 surf_interval 步算一次（權重乘 k），每次抽 surf_frac 的有效顆粒；
    權重在 surf_from_iter → surf_ramp_until 線性從 0 升到 surf_reg。出處：🟨 鄰域 PCA 平面是點雲處理常見做法、截斷 L1 是常見穩健懲罰；
    拿來約束 2DGS 面元 ⚠ 未查證是否已有人做。"""
    surf_from_iter: int = 1000
    surf_ramp_until: int = 10000
    surf_interval: int = 4
    surf_every: int = 100
    """每幾步重算近鄰與平面（顆數一變就立刻重算）；兩次之間平面固定、不帶梯度。"""
    surf_frac: float = 0.1
    surf_k: int = 6
    """Morton 近鄰數（兩種軸序各前後 k/2 => 2k 個候選）。"""
    surf_radius: float = 2.0
    """只用距離 <= 這個倍數 × 鄰居距離中位的鄰居（Morton 近似會混進遠點）。"""
    surf_flat: float = 0.1
    surf_min_w: float = 3.0
    surf_tau: float = 2.0
    surf_orient: float = 0.0
    rgb_l2_weight: float = 0.0
    rgb_huber_delta: float = 0.0
    """★ 2026-12-05 Huber 取代 L1（使用者「提案都做完」：Gemini 的 Annealed Huber）：>0 => 像素顏色項改成 smooth_l1(beta=δ)＝
    誤差 |e| <= δ 時 e²/(2δ)（二次、直接壓 MSE），|e| > δ 時 |e| − δ/2（線性、離群值不放大）；斜率在 δ 處接軌（=1）。
    配 nol2（L2 關，Huber 同時取代 L1＋L2）。δ 從這個值開始，增生結束後線性升到 rgb_huber_delta_end。0＝關（原本的 L1）。"""
    rgb_huber_delta_end: float = 0.0
    rgb_huber_ramp: str = "0.7,0.9"
    """δ 從 rgb_huber_delta 線性升到 rgb_huber_delta_end 的區間（總步數的比例；預設增生結束 70% 到 90%）。"""
    rgb_csg: bool = False
    """★ 2026-12-06 Gemini CSG-Loss（校準飽和增益）：像素顏色項整組（L1＋L2）換成
    u + β(√(u+ε²) − ε) + γu²/(1+(u/τ)²)，u＝|算繪 − GT|（每像素每通道），對所有元素取平均；外層 (1−λ_dssim)＝0.8 照舊（不再另乘）。
    推力（導數）＝1 + β/(2√(u+ε²)) + 2γu/(1+(u/τ)²)²：u→0 時 2.0、屋頂中位 0.0185 約 1.22、大誤差回落到 1（L1 的推力）。
    C 區（GT＝detach 的算繪）u＝0、|e| 的子梯度 0 => 零梯度。需配 rgb_l2_weight 0（取代 L2）、不能跟 rgb_huber_delta 同開。"""
    rgb_csg_beta: float = 0.04
    rgb_csg_eps: float = 0.02
    rgb_csg_gamma: float = 2.0
    rgb_csg_tau: float = 0.16
    rgb_csg_compile: bool = True
    """True＝用 torch.compile 融成一個 kernel（失敗就自動退回一般寫法，log 會印走哪條路）。"""
    """★ 2026-10-31 L1 混 L2（使用者：少數視角的強證據被 L1 的「每像素只投正負 1 票」稀釋）：
    loss 另加 (1−λ_dssim)×w×mean((I_hat−I)²)。誤差 e 的像素梯度＝sign(e)＋2we —— w=2 時 e≈0.25 的像素是純 L1 的 2 倍。"""
    vrs_mode: str = ""
    """★ 2026-11-08 誤差低的 tile 少算（`vrs.py`；使用者 10-09 的 VRS 想法、11-08「判準多作幾個假設」）。""＝關；
    random（π＝keep，對照）／error（上次被抽到時的逐 tile L1）／texture（GT 逐 tile 梯度強度）。保留的 tile 梯度乘 1/π（vrs_reweight）、跳過的 loss 與梯度 0；
    光柵器 lean 訓練 forward 用 pix_skip 略過（完整路徑的步照畫，但 loss 同樣遮）。"""
    vrs_keep: float = 0.6
    vrs_min_keep: float = 0.25
    vrs_from_iter: int = 3000
    vrs_reweight: bool = True
    vrs_tile: int = 16
    vrs_scored_only: bool = False
    """★ 11-08 v2：整塊都是不計分（塊外 C 區）的 tile 不參加抽樣（π＝1、照畫），保留比例只在計分 tile 上算。
    v1 的 error 模式把配額花在 C 區（loss 恆 0 => 誤差 0 => π 落到下限），而 C 區本來就便宜 => 像素少畫 46% 只省 2.7% 時間。"""


    def instantiate(self, *args, **kwargs) -> "MCMCCityGSV2MetricsModule":
        return MCMCCityGSV2MetricsModule(self)


class MCMCCityGSV2MetricsModule(CityGSV2MetricsModule):
    config: MCMCCityGSV2Metrics

    # ── 逐影像曝光補償（config.exposure_comp） ──
    def setup(self, stage: str, pl_module):
        super().setup(stage, pl_module)
        import weakref
        _dc0 = getattr(pl_module, "density_controller", None)
        object.__setattr__(self, "_dc_ref", weakref.ref(_dc0) if _dc0 is not None else None)   # ★ 11-15 depth_support_sfm_free 要用（不註冊成子模組）
        if bool(getattr(self.config, "depth_support_behind", False)):
            _dc = getattr(getattr(pl_module, "density_controller", None), "config", None)
            if not bool(getattr(self.config, "depth_support", False)) or not bool(getattr(_dc, "geom_gate_sampling", False)):
                print("⚠⚠ [depth-support] depth_support_behind 有開，但 metric depth_support="
                      f"{bool(getattr(self.config, 'depth_support', False))}、density geom_gate_sampling={bool(getattr(_dc, 'geom_gate_sampling', False))}"
                      " => behind 票不會影響抽樣（兩個都要 true）", flush=True)
        if str(getattr(self.config, "depth_cap_plane_dir", "") or ""):
            self._cap_plane_preload()
        _cmd = str(getattr(self.config, "depth_cap_mask_dir", "") or "")
        if _cmd:
            import os
            _dc = getattr(getattr(pl_module, "density_controller", None), "config", None)
            if float(getattr(self.config, "depth_cap_reg", 0.0) or 0.0) <= 0 and not bool(getattr(_dc, "hole_fill_demand", False)):
                print("⚠⚠ [cap-mask] depth_cap_mask_dir 有給，但 depth_cap_reg=0 且沒開 hole_fill_demand => 沒有上限圖，遮罩不會有作用", flush=True)
            if not os.path.isdir(_cmd):
                raise FileNotFoundError(f"[cap-mask] depth_cap_mask_dir 不存在：{_cmd}（tools/make_cap_masks.py 先產生）")
        self._sfm_xyz = None
        self._sfm_r = float(getattr(self.config, "depth_support_sfm_radius", 0.0))
        k_nn = float(getattr(self.config, "depth_support_sfm_radius_nn", 0.0) or 0.0)
        if self._sfm_r > 0 or k_nn > 0:
            # ⚠ 不用 datamodule.point_cloud：task_cmp 的 best1 系列走 points_from ply => 那是 init PLY（SfM＋補點，補點也撒在海面上方的空中），
            #   拿它豁免會連浮塊一起放過。直接讀 COLMAP 的 points3D.bin（只有三角化過的點）。
            import os
            from internal.dataparsers.colmap_dataparser import ColmapDataParser
            root = pl_module.trainer.datamodule.hparams["path"]
            cands = [os.path.join(root, "sparse", "0", "points3D.bin"), os.path.join(root, "sparse", "points3D.bin")]
            f = next((x for x in cands if os.path.isfile(x)), None)
            if f is not None:
                self._sfm_xyz = ColmapDataParser.read_points3D_binary(f)[0]
                if k_nn > 0:
                    from .geom_gate import median_nn_distance
                    s = median_nn_distance(self._sfm_xyz)
                    self._sfm_r = k_nn * s
                    print(f"[depth-support] SfM 豁免半徑＝{k_nn:g} × 最近鄰中位 {s:.5g} ＝ {self._sfm_r:.5g}（場景單位）", flush=True)
            print(f"[depth-support] SfM 豁免：半徑 {self._sfm_r:g}、"
                  f"{f'{len(self._sfm_xyz):,} 個 SfM 點（{f}）' if f else f'⚠⚠ 找不到 points3D.bin（{cands}）=> 不會生效'}", flush=True)
        if not getattr(self.config, "exposure_comp", False):
            return
        n = len(pl_module.trainer.datamodule.dataparser_outputs.train_set)
        # 參數在 setup 依訓練集大小建立（fit／test 都建 => 從 ckpt 載入時 state_dict 對得上）
        self.ex_logit = torch.nn.Parameter(torch.zeros(n))
        self.ex_bias = torch.nn.Parameter(torch.zeros(n))
        self.register_buffer("ex_lum", torch.full((n,), float("nan")))     # 各訓練影像渲染亮度的 EMA（擬合全域曲線用）
        self.register_buffer("ex_curve", torch.zeros(2))                   # (a, c)：la ≈ a·log L + c
        print(f"[exposure] 逐影像曝光補償：{n} 張訓練影像 x（log 增益" + ("＋偏移" if self.config.exposure_bias else "") +
              f"），lr {self.config.exposure_lr:g}，從 step {self.config.exposure_from_iter} 起", flush=True)

    def training_setup(self, pl_module):
        opt, sch = super().training_setup(pl_module)
        if getattr(self.config, "exposure_comp", False):
            params = [self.ex_logit] + ([self.ex_bias] if self.config.exposure_bias else [])
            opt = list(opt) + [torch.optim.Adam(params, lr=self.config.exposure_lr, eps=1e-15)]
        return opt, sch

    def _exposure_apply(self, step, batch, outputs):
        camera = batch[0]
        k = int(camera.idx)
        r = outputs["render"]
        with torch.no_grad():
            lum = r.detach().mean()
            old = self.ex_lum[k]
            self.ex_lum[k] = lum if torch.isnan(old) else 0.9 * old + 0.1 * lum
        if step < self.config.exposure_from_iter:
            return outputs
        g = torch.exp(self.ex_logit[k] - self.ex_logit.mean())
        out = dict(outputs)
        out["render"] = g * r + ((self.ex_bias[k] - self.ex_bias.mean()) if self.config.exposure_bias else 0.0)
        if not getattr(self, "_ex_announced", False):
            self._ex_announced = True
            print(f"[exposure] ✅ 首次觸發 step={step}：影像 {k} 增益 {float(g):.4f}", flush=True)
        return out

    def _exposure_curve(self):
        """從訓練影像學到的 la（置中）與渲染亮度擬合 la ≈ a·log L + c（新視角用它預測增益）。"""
        with torch.no_grad():
            m = torch.isfinite(self.ex_lum) & (self.ex_lum > 1e-4)
            if int(m.sum()) < 10:
                return
            x = torch.log(self.ex_lum[m]); y = (self.ex_logit - self.ex_logit.mean())[m]
            xm, ym = x.mean(), y.mean()
            a = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum().clamp_min(1e-12)
            self.ex_curve[0] = a; self.ex_curve[1] = ym - a * xm

    def get_validate_metrics(self, pl_module, gaussian_model, batch, outputs):
        metrics, pbar = super().get_validate_metrics(pl_module, gaussian_model, batch, outputs)
        if getattr(self.config, "exposure_comp", False):
            self._exposure_curve()
            gt = batch[1][1]
            r = outputs["render"]
            g = torch.exp(self.ex_curve[0] * torch.log(r.detach().mean().clamp_min(1e-4)) + self.ex_curve[1])
            mse = ((g * r).clamp(0, 1) - gt).pow(2).mean()
            metrics["psnr_ex"] = -10 * torch.log10(mse.clamp_min(1e-12))
            pbar["psnr_ex"] = True
        return metrics, pbar

    def _block_mask_get(self, name, hw, device):
        """本影像的三值遮罩（device 上的 uint8 [H, W]）；沒有遮罩檔 => None（該影像照常計分）。
        CPU 快取以（影像名, 解析度）為鍵；上一次搬上 device 的那張留著（11-05：渲染前取不計分像素與 loss 共用同一張）。"""
        import os
        import numpy as np
        from PIL import Image
        cache = self.__dict__.setdefault("_bm_cache", {})
        # 鍵含解析度（10-24）：train_res_schedule 降解析度時 GT 會變小，只按影像名快取會把低解析度遮罩帶到全解析度
        key = (name, tuple(hw))
        last = getattr(self, "_bm_dev", None)
        if last is not None and last[0] == key and last[1].device == device:
            return last[1]
        m = cache.get(key)
        if m is None:
            p = os.path.join(self.config.block_mask_dir, os.path.basename(str(name)))
            if not os.path.exists(p):
                miss = self.__dict__.setdefault("_bm_miss", set())
                if not miss:
                    print(f"⚠⚠ [block-mask] 找不到遮罩 {p}（該影像照常計分；之後只計數）", flush=True)
                miss.add(name)
                return None
            t = torch.from_numpy(np.array(Image.open(p)))[None, None].float()
            m = torch.nn.functional.interpolate(t, size=tuple(hw), mode="nearest")[0, 0].to(torch.uint8)
            if bool(getattr(self.config, "block_mask_b_as_c", False)):
                if not getattr(self, "_bm_bc_announced", False):
                    self._bm_bc_announced = True
                    print(f"[block-mask] ✅ 首次觸發 B 區當成不計分（block_mask_b_as_c）：{os.path.basename(str(name))} B 佔 {float((m == 2).float().mean()):.3f} -> 0", flush=True)
                m = torch.where(m == 2, torch.zeros_like(m), m)
            _cas = str(getattr(self.config, "block_mask_c_as", "") or "").lower()
            if _cas in ("a", "b"):   # ★ 11-30 C 區改當 A／B
                if not getattr(self, "_bm_ca_announced", False):
                    self._bm_ca_announced = True
                    print(f"[block-mask] ✅ 首次觸發 C 區改當 {_cas.upper()}（block_mask_c_as）：{os.path.basename(str(name))} C 佔 {float((m == 0).float().mean()):.3f}", flush=True)
                m = torch.where(m == 0, torch.full_like(m, 1 if _cas == "a" else 2), m)
            cache[key] = m
        m = m.to(device, non_blocking=True)
        self._bm_dev = (key, m)
        return m

    def block_mask_skip(self, name, hw, device):
        """★ 2026-11-05 renderer `skip_unscored_pixels`：本影像的不計分像素（C 區）=> uint8 [H*W]，1＝光柵器略過。
        沒開塊外遮罩或找不到遮罩檔 => None（照常渲染）。"""
        if not getattr(self.config, "block_mask_dir", ""):
            return None
        m = self._block_mask_get(name, hw, device)
        if m is None:
            return None
        return (m == 0).to(torch.uint8).contiguous().view(-1)

    def block_mask_non_a(self, name, hw, device):
        """★ 2026-11-28 renderer `vc_value_a_only`：本影像「不是 A 區」的像素（B＋C）=> uint8 [H*W]，1＝這個像素的 T·α 不算價值。"""
        if not getattr(self.config, "block_mask_dir", ""):
            return None
        m = self._block_mask_get(name, hw, device)
        if m is None:
            return None
        return (m != 1).to(torch.uint8).contiguous().view(-1)

    def _block_mask_apply(self, pl_module, step, batch, outputs):
        name, gt = batch[1][0], batch[1][1]
        m = self._block_mask_get(name, tuple(gt.shape[-2:]), gt.device)
        if m is None:
            return batch, outputs
        self._bm_cur = m      # 10-31：本步的遮罩（單側「不能看穿」只在 A 像素上算）
        bg = getattr(pl_module, "_last_bg", None)
        if bg is None:
            raise RuntimeError("block_mask_dir 需要 GaussianSplatting._last_bg（本步背景色）")
        if not getattr(self, "_bm_announced", False):
            self._bm_announced = True
            rb = bool(pl_module.hparams.get("random_background", False))
            print(f"[block-mask] ✅ 首次觸發 step={step} {name}：A {float((m == 1).float().mean()):.3f}／B {float((m == 2).float().mean()):.3f}／"
                  f"C {float((m == 0).float().mean()):.3f}；隨機背景 {rb}" + ("" if rb else "  ⚠⚠ 背景固定 => B 只壓到背景色、壓不到透明"), flush=True)
        r = outputs["render"]
        Bm = (m == 2)[None]; Cm = (m == 0)[None]
        gtf = gt if gt.is_floating_point() else gt.float() / 255.0
        g2 = torch.where(Bm, bg.to(gtf.dtype).view(3, 1, 1).expand_as(gtf), gtf)
        g2 = torch.where(Cm, r.detach().to(gtf.dtype), g2)
        out = dict(outputs)
        if bool(getattr(self.config, "fused_reg", False)):
            out["render"] = torch.where(Cm, r.detach(), r)     # ★ 11-21 #8：值與梯度都和下面那行逐位元相同，少 3 個影像大小的 kernel
        else:
            c = Cm.to(r.dtype)
            out["render"] = r * (1 - c) + r.detach() * c
        batch = (batch[0], (name, g2) + tuple(batch[1][2:])) + tuple(batch[2:])
        return batch, out

    def _geom_gate_step(self, gaussian_model, step, batch, metrics, pbar, opacities, under=None):
        """★ 2026-10-29 共面 loss＋深度支撐 => 閘門（bool [N]，掛在 gaussian_model._geom_gate 給 density controller 抽樣用）。
        兩者都沒開或還沒到起始步 => 回傳 None（訓練行為與原本完全相同）。"""
        c = self.config
        use_plane = (float(getattr(c, "plane_reg", 0.0)) > 0 or float(getattr(c, "geom_gate_tau", -1.0)) >= 0) \
            and step >= int(getattr(c, "plane_from_iter", 1000))
        use_ds = bool(getattr(c, "depth_support", False)) and step >= int(getattr(c, "depth_support_from_iter", 1000))
        _vst = getattr(gaussian_model, "_trim_state", None) or {}
        use_vis = float(getattr(c, "vis_gate_tau", -1.0)) >= 0 and step >= int(getattr(c, "vis_gate_from_iter", 1000))
        if use_vis and not ("VS" in _vst and "VW" in _vst):
            if not getattr(self, "_vis_warned", False) and step >= int(getattr(c, "vis_gate_from_iter", 1000)) + 1000:
                self._vis_warned = True
                print("⚠⚠ [vis-gate] 拿不到 renderer 的 VS 快照（vis_snapshot／trim_running_vc 沒開？）=> 熵閘門不會生效", flush=True)
            use_vis = False
        if not (use_plane or use_ds or use_vis):
            return None
        from .geom_gate import morton_neighbors, quat_normals, plane_q, plane_loss, DepthSupport
        xyz = gaussian_model.get_xyz
        n = xyz.shape[0]
        gate = torch.ones(n, dtype=torch.bool, device=xyz.device)
        _behind = None
        if use_plane:
            nrm = quat_normals(gaussian_model.get_rotations())
            od = opacities.detach()
            st = getattr(self, "_plane_state", None)
            if st is None or st["n"] != n or step - st["step"] >= int(c.plane_every):
                with torch.no_grad():
                    s1 = gaussian_model.get_scales().detach().max(dim=-1).values
                    s1 = s1.clamp_min(s1.median())
                    nbr = morton_neighbors(xyz, int(c.plane_k))
                    q, sw = plane_q(xyz.detach(), nrm.detach(), s1, od, nbr, c.plane_sigma, c.plane_radius)
                st = self._plane_state = {"n": n, "step": step, "nbr": nbr, "s1": s1, "q": q, "sw": sw}
                if not getattr(self, "_plane_announced", False) or step % 2000 == 0:
                    self._plane_announced = True
                    valid = sw > 0.05
                    print(f"[geom-plane] {'✅ 首次觸發' if step < int(c.plane_from_iter) + int(c.plane_every) else '　'} step={step} N={n:,}："
                          f"有共面鄰居 {100 * float(valid.float().mean()):.1f}%、q 中位 {float(q[valid].median()) if bool(valid.any()) else float('nan'):.3f}、"
                          f"q<tau({c.geom_gate_tau:g}) {100 * float(((q < c.geom_gate_tau) & valid).float().mean()):.1f}%", flush=True)
            if float(c.plane_reg) > 0:
                m = max(1, int(n * float(c.plane_frac)))
                idx = torch.randint(0, n, (m,), device=xyz.device)
                lp = plane_loss(xyz, nrm, st["s1"], od, st["nbr"], idx, c.plane_sigma, c.plane_radius)
                metrics["loss"] = metrics["loss"] + float(c.plane_reg) * lp
                metrics["plane"] = lp.detach()
                pbar["plane"] = False
            if float(c.geom_gate_tau) >= 0:
                gate &= ~((st["q"] < float(c.geom_gate_tau)) & (st["sw"] > 0.05))
        if use_ds:
            ds = getattr(self, "_depth_support", None)
            if ds is None:
                _bh = bool(getattr(c, "depth_support_behind", False))
                ds = self._depth_support = DepthSupport(c.depth_support_delta_front, c.depth_support_delta_back, int(c.depth_support_window),
                                                        rule=str(getattr(c, "depth_support_rule", "mean") or "mean"),
                                                        behind_margin=float(c.depth_support_behind_margin) if _bh else None,
                                                        behind_max=float(getattr(c, "depth_support_behind_max", 0.05)))
                print(f"[depth-support] 規則 {ds.rule}、每 {int(getattr(c, 'depth_support_interval', 1) or 1)} 步累積一次、視窗 {int(c.depth_support_window)} 步"
                      + (f"｜behind 票（只擋 MCMC 抽母點）：r 在 ({ds.bm:g}, {ds.bmax:g})、過半" if _bh else ""), flush=True)
            inv = batch[2] if len(batch) > 2 else None
            if isinstance(inv, tuple):
                inv = inv[0]
            if inv is None:
                if not getattr(self, "_ds_warned", False):
                    self._ds_warned = True
                    print("⚠⚠ [depth-support] 拿不到單目深度（batch[2] 是 None：skip_unused_depth 跳過了？）=> 深度支撐不會生效"
                          + ("（behind 票也不會生效）" if ds.bm is not None else ""), flush=True)
            else:
                cam = batch[0]
                _k = int(getattr(c, "depth_support_interval", 1) or 1)
                _sf = None
                _vote_sfm = bool(getattr(c, "depth_support_sfm_free", False))
                if (_vote_sfm or bool(getattr(c, "depth_support_nocon", False))) and (_k <= 1 or step % _k == 0):
                    _dcr = getattr(self, "_dc_ref", None)
                    _dc = _dcr() if _dcr is not None else None
                    _sf = _dc.sfm_free_cover(xyz, batch[1][0]) if _dc is not None and hasattr(_dc, "sfm_free_cover") else None
                    if _sf is None and not getattr(self, "_dsf_warned", False) and step > 50:
                        self._dsf_warned = True
                        print(f"⚠⚠ [depth-support] step {step}：depth_support_sfm_free／nocon 開著但拿不到 SfM 觀測格（density 的 sfm_vis_gate 沒開？相機對不到？）=> 這次只比先驗", flush=True)
                done = (ds.update(step, xyz, cam.world_to_camera, cam.fx, cam.fy, cam.cx, cam.cy, int(cam.width), int(cam.height), inv.to(xyz.device), sfm=_sf, sfm_vote=_vote_sfm)
                        if _k <= 1 or step % _k == 0 else False)
                exempt = ""
                if done and getattr(self, "_sfm_xyz", None) is not None and ds.support is not None and ds.support.shape[0] == n:
                    from .geom_gate import SfMVoxels
                    if getattr(self, "_sfm_vox", None) is None:
                        self._sfm_vox = SfMVoxels(self._sfm_xyz, self._sfm_r, xyz.device)
                    near = self._sfm_vox.near(xyz.detach())
                    k_ex = int((near & ~ds.support).sum())
                    ds.support |= near
                    exempt = f"、SfM 豁免 {k_ex:,} 顆（離 SfM 點近的 {100 * float(near.float().mean()):.1f}%）"
                if done and (not getattr(self, "_ds_announced", False) or step % 2000 < int(c.depth_support_window)):
                    _bhs = ""
                    if ds.behind is not None and ds.behind.shape[0] == n:
                        _ob = ds.behind & (opacities.detach().reshape(-1) > 0.5)
                        _nb = int(ds.behind.sum())
                        _bhs = (f"｜behind（表面後 {100 * ds.bm:g}～{100 * ds.bmax:g}%、過半）{100 * ds.last.get('behind', 0.0):.2f}%＝{_nb:,} 顆，"
                                f"其中不透明（o>0.5）{100 * int(_ob.sum()) / max(_nb, 1):.1f}%")
                    print(f"[depth-support] {'✅ 首次判定' if not getattr(self, '_ds_announced', False) else '　'} step={step}："
                          f"視窗內看過 >=3 次 {100 * ds.last['seen']:.1f}%、一直在前方 {100 * ds.last['front']:.2f}%、從未貼面 {100 * ds.last['never']:.2f}%"
                          f"{exempt}{_bhs}"
                          + (f"｜SfM 備援：視窗內用到 {100 * ds.last.get('alt', 0.0):.1f}% 顆、主要靠 SfM 判在前方 {100 * ds.last.get('front_alt', 0.0):.2f}%"
                             if bool(getattr(c, "depth_support_sfm_free", False)) else "")
                          + (f"｜完全沒有幾何約束 {100 * ds.last.get('nocon', 0.0):.2f}% 顆" if bool(getattr(c, "depth_support_nocon", False)) else ""), flush=True)
                    self._ds_announced = True
                if ds.support is not None and ds.support.shape[0] == n:
                    gate &= ds.support
                if ds.behind is not None:
                    _behind = ds.behind
        if use_vis:
            for _k in ("VS", "VW"):                  # MCMC 加點接在尾端 => 補 0（VW＝0＝沒資訊；與 renderer `_trim_state` 的補法相同）
                if _vst[_k].shape[0] < n:
                    _vst[_k] = torch.cat([_vst[_k], torch.zeros(n - _vst[_k].shape[0], dtype=_vst[_k].dtype, device=_vst[_k].device)])
        if use_vis and _vst["VS"].shape[0] == n and _vst["VW"].shape[0] == n:
            off = vis_gate_off(_vst["VS"], _vst["VW"], float(c.vis_gate_tau),
                               under if bool(getattr(c, "vis_gate_need_under", False)) else None,
                               need_under=bool(getattr(c, "vis_gate_need_under", False)))
            gate &= ~off
            if not getattr(self, "_vis_gate_announced", False) or step % 2000 == 0:
                _op = opacities.detach().reshape(-1) > 0.5
                print(f"[vis-gate] {'✅ 首次觸發 ' if not getattr(self, '_vis_gate_announced', False) else ''}step={step}：VS < {c.vis_gate_tau:g} 進閘門外 "
                      f"{int(off.sum()):,}／{n:,}（不透明的 {int((off & _op).sum()):,}／{int(_op.sum()):,}）；沒有快照（新點／剛搬家）{int((_vst['VW'] == 0).sum()):,}"
                      + ((f"｜只算 v4 也判地下的：地下票 {int((under > 0).sum()):,} 顆" if under is not None and under.shape[0] == n
                          else "｜⚠⚠ 要求 v4 地下票但拿不到（sfm_vis 沒開或還沒投票）=> 這步一顆都不進閘門外")
                         if bool(getattr(c, "vis_gate_need_under", False)) else ""), flush=True)
                self._vis_gate_announced = True
        gaussian_model._geom_gate = gate
        if bool(getattr(c, "depth_support_behind", False)):
            # ★ 11-11 behind 只給 MCMC 抽母點（density _geom_gate_probs 優先讀這個）；熵／下壓力仍只看 gate。沒開＝不設這個屬性（行為與之前相同）
            gaussian_model._geom_gate_samp = gate & ~_behind if _behind is not None and _behind.shape[0] == n else gate
        metrics["gate_off"] = (~gate).float().mean()
        pbar["gate_off"] = False
        return gate

    def _surf_step(self, gaussian_model, step, metrics, pbar, opacities):
        """鄰域平面約束（config.surf_*）；沒開、還沒到起始步、不是第 k 步 => 不動 loss。"""
        c = self.config
        lam = float(getattr(c, "surf_reg", 0.0))
        k = int(getattr(c, "surf_interval", 1) or 1)
        if lam <= 0 or step < int(c.surf_from_iter) or (k > 1 and step % k != 0):
            return
        from .geom_gate import morton_neighbors, quat_normals, surf_planes, surf_loss
        xyz = gaussian_model.get_xyz
        n = xyz.shape[0]
        st = getattr(self, "_surf_state", None)
        if st is None or st["n"] != n or step - st["step"] >= int(c.surf_every):
            with torch.no_grad():
                nbr = morton_neighbors(xyz.detach(), int(c.surf_k))
                C, NH, R, F, W = surf_planes(xyz.detach(), opacities.detach(), nbr, float(c.surf_radius))
                del nbr
                valid = (F < float(c.surf_flat)) & (W >= float(c.surf_min_w)) & (R > 0)
                deg = float((torch.isinf(F) & (W >= float(c.surf_min_w))).float().mean())   # 11-01 修正後排除的退化鄰域
                st = self._surf_state = {"n": n, "step": step, "C": C, "NH": NH, "R": R, "idx": valid.nonzero(as_tuple=True)[0], "deg": deg}
        ramp = 1.0
        if int(c.surf_ramp_until) > int(c.surf_from_iter):
            ramp = min(1.0, (step - int(c.surf_from_iter)) / float(int(c.surf_ramp_until) - int(c.surf_from_iter)))
        vidx = st["idx"]
        if vidx.numel() == 0:
            return
        idx = vidx[torch.randint(0, vidx.numel(), (max(1, int(n * float(c.surf_frac))),), device=vidx.device)]
        nrm = quat_normals(gaussian_model.get_rotations()[idx])
        lp, lo, trunc = surf_loss(xyz[idx], nrm, st["C"][idx], st["NH"][idx], st["R"][idx], float(c.surf_tau))
        loss = lp + float(c.surf_orient) * lo
        metrics["loss"] = metrics["loss"] + lam * ramp * k * loss
        metrics["surf"] = loss.detach()
        pbar["surf"] = False
        bad = not (-1e-3 <= float(lo) <= 1 + 1e-3)   # 1 − |cos| 只可能在 [0, 1]；超出 => 法向沒正規化（11-01 的 bug）
        if bad or not getattr(self, "_surf_announced", False) or (st["step"] == step and step % 2000 < int(c.surf_every)):
            print(f"[surf] {'⚠⚠ 朝向項超出 [0,1]' if bad else ('✅ 首次觸發' if not getattr(self, '_surf_announced', False) else '　')} step={step} N={n:,}："
                  f"有效（平坦且有不透明鄰居）{100 * vidx.numel() / n:.1f}%、退化排除 {100 * st['deg']:.2f}%、本步抽 {idx.numel():,}、位置項 {float(lp):.3f}、"
                  f"被截斷（> tau）{100 * trunc:.1f}%、朝向項 {float(lo):.3f}、權重 {lam * ramp:g}（漸增 {100 * ramp:.0f}%）", flush=True)
            self._surf_announced = True

    def depth_cap_map(self, batch, step, demand: bool = False):
        """★ 2026-11-11 渲染前呼叫（GaussianSplatting.training_step）：本步要不要算逐貢獻深度上限 => 上限圖 float32 [H, W]
        （1／((1+margin)·z_先驗)；0＝不設上限）或 None（這一步不算）。step＝trainer.global_step + 1（與 get_train_metrics 收到的相同）。
        ★ 11-11 規格 2 §2：demand＝True（density 的需求地圖補貨事件步）時即使這一步不算 loss 也交出上限圖（光柵器才會算落後權重 W）；
        loss 只在原本的步算（`_cap_cur`）；`_cap_map_cur`＝這一步交出去的上限圖（給補貨的可觀測性用）。"""
        c = self.config
        self._cap_cur = None
        self._cap_map_cur = None
        w = float(getattr(c, "depth_cap_reg", 0.0) or 0.0)
        k = int(getattr(c, "depth_cap_interval", 1) or 1)
        _until = int(getattr(c, "depth_cap_until_iter", 0) or 0)
        want_loss = (w > 0 and step >= int(getattr(c, "depth_cap_from_iter", 0) or 0) and (k <= 1 or step % k == 0)
                     and not (_until > 0 and step >= _until))
        if not (want_loss or demand):
            return None
        inv = batch[2] if len(batch) > 2 else None
        if isinstance(inv, (tuple, list)):
            inv = inv[0]
        if inv is None or not torch.is_tensor(inv):
            if not getattr(self, "_cap_warned", False):
                self._cap_warned = True
                print(f"⚠⚠ [depth-cap] 拿不到先驗深度（這張沒有深度圖？）=> 這一步不算（step={step}；之後不再提醒）", flush=True)
            return None
        name, gt = batch[1][0], batch[1][1]
        hw = tuple(gt.shape[-2:])
        g = inv.reshape(inv.shape[-2:]).to(gt.device).float()
        g_native = g                                          # ★ 12-05 解析海面上限要用原解析度的先驗（與原本的逐張檔同解析度）
        if tuple(g.shape) != hw:
            g = torch.nn.functional.interpolate(g[None, None], size=hw, mode="nearest")[0, 0]
        cap = torch.where(g > 1e-6, g / (1.0 + float(c.depth_cap_margin)), torch.zeros_like(g))
        if getattr(c, "block_mask_dir", ""):
            m = self._block_mask_get(name, hw, gt.device)
            if m is not None:
                cap = cap * (m == 1)
        if getattr(c, "depth_cap_mask_dir", ""):
            cap = self._cap_mask_apply(cap, name, hw, step)
        if bool(getattr(c, "depth_cap_land_off", False)):
            cap = torch.zeros_like(cap)                       # ★ 11-29 只留海面平面上限（平面只補 cap == 0 的像素）
        if getattr(c, "depth_cap_plane_obj", ""):
            cap = self._cap_plane_apply(cap, name, hw, gt.device, step, ent=self._sea_cap_analytic(batch[0], g_native))
        elif getattr(c, "depth_cap_plane_dir", ""):
            cap = self._cap_plane_apply(cap, name, hw, gt.device, step)
        cap = cap.contiguous()
        self._cap_map_cur = cap
        self._cap_cur = cap if want_loss else None
        return cap

    def _entropy_mode(self, step):
        """二元熵這一步的 (權重, 方向, 階段)。階段 ""＝原本、"both"＝單向切回雙向之後、"r2"＝兩輪流程的第二輪（只往 0、權重 opacity_entropy_round2_reg）。
        沒開第二輪時與原本逐位元相同：opacity_entropy_reg <= 0 => 權重 0（原本外層就跳過，不看 both_reg）。"""
        c = self.config
        ew = float(getattr(c, "opacity_entropy_reg", 0.0))
        r2f = int(getattr(c, "opacity_entropy_round2_from", 0) or 0)
        if r2f > 0 and step >= r2f:
            w2 = float(getattr(c, "opacity_entropy_round2_reg", -1.0))
            return (w2 if w2 >= 0 else ew), "down", "r2"
        side = str(getattr(c, "opacity_entropy_side", "both"))
        if ew <= 0:
            return 0.0, side, ""
        bf = int(getattr(c, "opacity_entropy_both_from_iter", -1))
        if side == "down" and 0 <= bf <= step:
            bw = float(getattr(c, "opacity_entropy_both_reg", -1.0))
            return (bw if bw >= 0 else ew), "both", "both"
        return ew, side, ""

    def _sea_front_step(self, step, batch, outputs, metrics, pbar):
        """★ 11-17 規格 6 seafront（config.sea_front_*）；不是完整路徑步、拿不到 surf_depth、沒有遮罩就不動 loss。"""
        import os
        import numpy as np
        from PIL import Image
        c = self.config
        w = float(getattr(c, "sea_front_reg", 0.0) or 0.0)
        if w <= 0:
            return
        k = int(getattr(c, "lambda_normal_interval", 1) or 1)
        if k > 1 and step % k != 0:
            return
        if "surf_depth" not in outputs or "rend_alpha" not in outputs:
            if not getattr(self, "_sf_warned", False):
                self._sf_warned = True
                print(f"⚠⚠ [sea-front] 這一步沒有 surf_depth／rend_alpha（不是完整路徑？）=> 不算（step={step}）", flush=True)
            return
        name, gt = batch[1][0], batch[1][1]; hw = tuple(gt.shape[-2:]); dev = gt.device
        cache = self.__dict__.setdefault("_sf_cache", {}); miss = self.__dict__.setdefault("_sf_miss", set())
        key = os.path.basename(str(name)); ent = cache.get(key)
        if ent is None and key not in miss:
            d = str(c.sea_front_dir); p, pn = os.path.join(d, key + ".npy"), os.path.join(d, key + "_n.png")
            if os.path.exists(p) and os.path.exists(pn):
                ent = (torch.from_numpy(np.load(p).astype(np.float16)), torch.from_numpy(np.array(Image.open(pn)) > 0)); cache[key] = ent
            else:
                miss.add(key)
        if ent is None:
            return
        inv = ent[0].to(dev).float(); nm_ = ent[1].to(dev)
        if tuple(inv.shape) != hw:
            inv = torch.nn.functional.interpolate(inv[None, None], size=hw, mode="nearest")[0, 0]
            nm_ = torch.nn.functional.interpolate(nm_[None, None].float(), size=hw, mode="nearest")[0, 0] > 0.5
        m = nm_ & (inv > 1e-6) & (outputs["rend_alpha"].reshape(hw).detach() > 0.5)
        if getattr(c, "block_mask_dir", ""):
            bm = self._block_mask_get(name, hw, dev)
            if bm is not None:
                m = m & (bm == 1)
        n = int(m.sum())
        if n < 100:
            return
        z = outputs["surf_depth"].reshape(hw)
        r = z * inv                                                   # z_render / z_平面
        pen = torch.relu(1.0 / (1.0 + float(c.sea_front_margin)) - r)
        loss = pen[m].mean()
        metrics["loss"] = metrics["loss"] + w * k * loss
        metrics["sea_front"] = loss.detach(); pbar["sea_front"] = False
        if not getattr(self, "_sf_announced", False) or step % 2000 == 0:
            with torch.no_grad():
                frac = float((pen[m] > 0).float().mean())
            print(f"[sea-front] {'✅ 首次觸發' if not getattr(self, '_sf_announced', False) else '　'} step={step}：窄遮罩像素 {n / (hw[0] * hw[1]):.3f}、"
                  f"比平面淺超過 {float(c.sea_front_margin):.0%} 的 {frac:.3f}、loss {float(loss):.4f}（權重 {w}×{k}；缺檔 {len(miss)} 張）", flush=True)
            self._sf_announced = True

    @staticmethod
    def _cap_plane_load(d, key):
        """讀一張平面外推深度（float16 逆深度＋uint8 種類）；缺檔回 None。訓練迴圈與背景預讀共用 => 值逐位元相同。"""
        import os
        import numpy as np
        from PIL import Image
        p, pk = os.path.join(d, key + ".npy"), os.path.join(d, key + "_k.png")
        if os.path.exists(p) and os.path.exists(pk):
            return (torch.from_numpy(np.load(p).astype(np.float16)), torch.from_numpy(np.array(Image.open(pk)).astype(np.uint8)))
        return None

    def _cap_plane_preload(self):
        """★ 11-18 平面上限的檔案在背景執行緒先讀進 CPU 快取（逐位元相同，只搬時間）。
        實測（b1 增生期逐段計時）：海面寬遮罩上限讓每 8 步一次的完整步 forward 7.6 -> 33.2 ms，主因是每張第一次用到時在訓練迴圈裡同步讀硬碟。
        背景執行緒還沒讀到的那張 => 訓練迴圈照舊自己讀（同一個函式、同樣的值）。"""
        import os
        import threading
        from concurrent.futures import ThreadPoolExecutor
        d = str(self.config.depth_cap_plane_dir)
        if not os.path.isdir(d):
            return
        cache = self.__dict__.setdefault("_pl_cache", {})
        keys = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy"))

        def _one(k):
            if k not in cache:
                try:
                    ent = self._cap_plane_load(d, k)
                    if ent is not None:
                        cache.setdefault(k, ent)
                except Exception:
                    pass

        def _run():
            import time
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(_one, keys))
            print(f"[cap-plane] 背景預讀完成：{len(cache):,}／{len(keys):,} 張，{time.time() - t0:.1f} s", flush=True)

        threading.Thread(target=_run, daemon=True, name="cap_plane_preload").start()
        print(f"[cap-plane] 背景預讀開始：{len(keys):,} 張（{d}）", flush=True)

    @staticmethod
    def _csg_eager(pred, gt, b: float, e: float, g: float, it2: float):
        u = (pred - gt).abs()
        return (u + b * (torch.sqrt(u + e * e) - e) + g * u * u / (1.0 + it2 * u * u)).mean()

    def _csg_loss(self, pred, gt):
        c = self.config
        args = (float(c.rgb_csg_beta), float(c.rgb_csg_eps), float(c.rgb_csg_gamma), 1.0 / float(c.rgb_csg_tau) ** 2)
        f = self._csg_fn
        if f is not self._csg_eager:
            try:
                out = f(pred, gt, *args)
                if not getattr(self, "_csg_checked", False):        # 第一次：編譯版與一般寫法的值要一樣
                    self._csg_checked = True
                    ref = self._csg_eager(pred.detach(), gt.detach(), *args)
                    print(f"[rgb-csg] torch.compile 版自檢：值 {float(out):.6f} vs 一般寫法 {float(ref):.6f}（差 {abs(float(out) - float(ref)):.2e}）", flush=True)
                return out
            except Exception as ex:
                print(f"⚠⚠ [rgb-csg] torch.compile 失敗（{type(ex).__name__}: {str(ex)[:120]}）=> 退回一般寫法", flush=True)
                self._csg_fn = self._csg_eager
        return self._csg_eager(pred, gt, *args)

    def _csg_install(self, step):
        c = self.config
        if float(getattr(c, "rgb_l2_weight", 0.0) or 0.0) > 0:
            raise ValueError("rgb_csg 取代 L1＋L2：要配 rgb_l2_weight 0（arm 元件 csg 會自動關）")
        if float(getattr(c, "rgb_huber_delta", 0.0) or 0.0) > 0:
            raise ValueError("rgb_csg 跟 rgb_huber_delta 不能同開")
        self._csg_fn = self._csg_eager
        how = "一般寫法"
        if bool(getattr(c, "rgb_csg_compile", True)):
            try:
                self._csg_fn = torch.compile(self._csg_eager)
                how = "torch.compile（第一次呼叫時編譯）"
            except Exception as ex:
                how = f"一般寫法（torch.compile 不能用：{type(ex).__name__}）"
        self.rgb_diff_loss_fn = self._csg_loss
        b, e, g, t = float(c.rgb_csg_beta), float(c.rgb_csg_eps), float(c.rgb_csg_gamma), float(c.rgb_csg_tau)
        d = lambda u: 1 + b / (2 * (u + e * e) ** 0.5) + 2 * g * u / (1 + (u / t) ** 2) ** 2
        print(f"[rgb-csg] ✅ 首次觸發 step={step}：像素顏色項 L1＋L2 => CSG（β {b:g}、ε {e:g}、γ {g:g}、τ {t:g}；{how}）｜"
              f"推力（未乘 0.8）u=0.005 {d(0.005):.3f}、0.0185 {d(0.0185):.3f}、0.0515 {d(0.0515):.3f}、0.1035 {d(0.1035):.3f}、0.3 {d(0.3):.3f}", flush=True)

    def _huber_update(self, pl_module, step):
        """★ 12-05 Huber：第一次把 rgb_diff_loss_fn 換成 smooth_l1；每步依進度更新 δ。"""
        c = self.config
        d0 = float(c.rgb_huber_delta); d1 = float(getattr(c, "rgb_huber_delta_end", 0.0) or 0.0) or d0
        a, b = (float(x) for x in str(getattr(c, "rgb_huber_ramp", "0.7,0.9")).split(","))
        T = max(int(getattr(pl_module.trainer, "max_steps", 0) or 0), 1)
        f = min(max((step / T - a) / max(b - a, 1e-9), 0.0), 1.0)
        self._huber_delta = d0 + (d1 - d0) * f
        if not getattr(self, "_huber_on", False):
            self._huber_on = True
            self.rgb_diff_loss_fn = lambda pred, gt: torch.nn.functional.smooth_l1_loss(pred, gt, beta=float(self._huber_delta))
            print(f"[rgb-huber] ✅ 首次觸發 step={step}：像素顏色項 L1 => Huber（smooth_l1），δ {d0:g} -> {d1:g}（總步數 {a:g}～{b:g}）"
                  f"{'⚠ L2 還開著' if float(getattr(c, 'rgb_l2_weight', 0.0) or 0.0) > 0 else '，L2 關'}", flush=True)
        elif step % 2000 == 0:
            print(f"[rgb-huber] step={step}：δ {self._huber_delta:.4f}", flush=True)

    def _sea_cap_analytic(self, cam, inv_native):
        """★ 12-05 解析海面上限（config.depth_cap_plane_obj）：回傳與 `_cap_plane_load` 同格式的 (逆深度 float16, 種類 uint8)，在 GPU 上算、不讀檔。"""
        an = getattr(self, "_sea_an", None)
        if an is None:
            from internal.utils.sea_cap_analytic import SeaCapAnalytic
            an = self._sea_an = SeaCapAnalytic(str(self.config.depth_cap_plane_obj), margin=0.01)
            print(f"[sea-cap-analytic] ✅ 海面上限改用解析計算：{an.path}｜海面格 {len(an.keys):,}、遠海層 {[L for L, _ in an.far]}、"
                  f"格邊長 {an.g:.5f}（不讀 cap_b<b>/ 逐張檔）", flush=True)
        return an.compute(cam.R, cam.T, cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, inv_native)

    def _cap_plane_apply(self, cap, name, hw, device, step, ent=None):
        """★ 11-17 平面上限（config.depth_cap_plane_dir／_kinds）：還沒有上限（cap == 0）、平面有外推深度、種類允許、塊內計分（A）的像素
        => 上限＝平面逆深度 / (1+margin)。CPU 快取原解析度（float16 逆深度＋uint8 種類）。缺檔 => 該張不動。可觀測性：本步與累計補上的像素比例。
        ★ 12-05 ent 有給（解析海面上限）=> 直接用，不讀檔、不進快取。"""
        import os
        import numpy as np
        from PIL import Image
        c = self.config
        cache = self.__dict__.setdefault("_pl_cache", {})
        miss = self.__dict__.setdefault("_pl_miss", set())
        acc = self.__dict__.setdefault("_pl_acc", [0.0, 0.0, 0.0])      # [像素, 補上的立面, 補上的海面]
        key = os.path.basename(str(name))
        if ent is None:
            ent = cache.get(key)
        if ent is None and key not in miss:
            d = str(c.depth_cap_plane_dir)
            p = os.path.join(d, key + ".npy")
            ent = self._cap_plane_load(d, key)
            if ent is not None:
                ent = cache.setdefault(key, ent)
            else:
                if not miss:
                    print(f"⚠⚠ [cap-plane] 找不到平面外推深度 {p}（該張不補；之後只計數）", flush=True)
                miss.add(key)
        if ent is None:
            return cap
        pinv = ent[0].to(device, non_blocking=True).float(); kd = ent[1].to(device, non_blocking=True)
        if tuple(pinv.shape) != tuple(hw):
            pinv = torch.nn.functional.interpolate(pinv[None, None], size=tuple(hw), mode="nearest")[0, 0]
            kd = torch.nn.functional.interpolate(kd[None, None].float(), size=tuple(hw), mode="nearest")[0, 0].round().to(torch.uint8)
        kinds = [{"facade": 1, "sea": 2}[k] for k in str(getattr(c, "depth_cap_plane_kinds", "sea")).split(",") if k in ("facade", "sea")]
        allow = torch.zeros_like(kd, dtype=torch.bool)
        for k in kinds:
            allow |= kd == k
        sel = allow & (pinv > 1e-6) & (cap <= 0)
        if getattr(c, "block_mask_dir", ""):
            m = self._block_mask_get(name, hw, device)
            if m is not None:
                sel &= (m == 1)
        out = torch.where(sel, pinv / (1.0 + float(c.depth_cap_margin)), cap)
        # ★ 11-18 統計留在 GPU（原本每步兩次 float(...) => GPU→CPU 同步）；只在印的時候才轉成 Python 數字
        n = float(cap.numel()); nf = (sel & (kd == 1)).sum(); ns = (sel & (kd == 2)).sum()
        acc[0] += n; acc[1] = acc[1] + nf; acc[2] = acc[2] + ns
        bucket = step // 2000
        if not getattr(self, "_pl_announced", False) or bucket != getattr(self, "_pl_bucket", -1):
            nf = float(nf); ns = float(ns)
            print(f"[cap-plane] {'✅ 首次觸發' if not getattr(self, '_pl_announced', False) else '　'} step={step}：本張補上 立面 {nf / n:.3f}、海面 {ns / n:.3f}｜"
                  f"累計 立面 {float(acc[1]) / max(acc[0], 1):.4f}、海面 {float(acc[2]) / max(acc[0], 1):.4f}（種類 {kinds}；缺檔 {len(miss)} 張）", flush=True)
            self._pl_announced = True; self._pl_bucket = bucket
        return out

    def _cap_mask_apply(self, cap, name, hw, step):
        """★ 11-12 規格 3 §3.1：上限圖 x 上限遮罩（config.depth_cap_mask_dir）。CPU 快取存遮罩原解析度的 bool（約 0.5 MB／張），
        用到時搬上 device 再 nearest 放大到 hw。缺檔 => 回傳全 0（該張不設上限）。可觀測性：保留的上限像素比例（本步＋累計）。"""
        import os
        import numpy as np
        from PIL import Image
        cache = self.__dict__.setdefault("_cm_cache", {})
        seen = self.__dict__.setdefault("_cm_seen", set())
        miss = self.__dict__.setdefault("_cm_miss", set())
        acc = self.__dict__.setdefault("_cm_acc", [0.0, 0.0])      # [遮罩前的上限像素, 遮罩後]
        d = str(self.config.depth_cap_mask_dir)
        key = str(name)
        seen.add(key)
        m = cache.get(key)
        if m is None and key not in miss:
            p = os.path.join(d, os.path.basename(key))
            if os.path.exists(p):
                m = torch.from_numpy(np.array(Image.open(p)) > 0)
                cache[key] = m
            else:
                if not miss:
                    print(f"⚠⚠ [cap-mask] 找不到上限遮罩 {p}（該張不設上限；之後只計數）", flush=True)
                miss.add(key)
        before = int((cap > 0).sum())
        if m is None:
            out = torch.zeros_like(cap)
        else:
            md = m.to(cap.device, non_blocking=True)
            if tuple(md.shape) != tuple(hw):
                md = torch.nn.functional.interpolate(md[None, None].float(), size=tuple(hw), mode="nearest")[0, 0] > 0.5
            out = cap * md
        after = int((out > 0).sum())
        acc[0] += before; acc[1] += after
        bucket = step // 2000
        if not getattr(self, "_cm_announced", False) or bucket != getattr(self, "_cm_bucket", -1):
            first = not getattr(self, "_cm_announced", False)
            self._cm_announced = True
            self._cm_bucket = bucket
            fm = len(miss) / max(len(seen), 1)
            warn = "  ⚠⚠ 缺檔超過 1%（bug，這一跑不能拿來比）" if fm > 0.01 else ""
            print(f"[cap-mask] {'✅ 首次觸發' if first else '　'} step={step} {os.path.basename(key)}：遮罩保留的上限像素 本步 "
                  f"{after / max(before, 1):.3f}、累計 {acc[1] / max(acc[0], 1):.3f}｜缺檔 {len(miss)}／{len(seen)} 張{warn}（{d}）", flush=True)
        return out

    def _normal_prior_get(self, name, hw, device):
        """單目法向先驗（normal_prior_dir）：CPU 快取原解析度 uint8 RGBA，用到時搬上 device、nearest 放大到 hw。回傳 (法向 [3,H,W], 遮罩 [H,W]) 或 None。"""
        import os
        import numpy as np
        from PIL import Image
        cache = self.__dict__.setdefault("_np_cache", {})
        miss = self.__dict__.setdefault("_np_miss", set())
        key = str(name)
        a = cache.get(key)
        if a is None:
            if key in miss:
                return None
            p = os.path.join(str(self.config.normal_prior_dir), os.path.splitext(os.path.basename(key))[0] + ".png")
            if not os.path.exists(p):
                if not miss:
                    print(f"⚠⚠ [normal-prior] 找不到先驗 {p}（該張不算；之後只計數）", flush=True)
                miss.add(key)
                return None
            a = torch.from_numpy(np.array(Image.open(p).convert("RGBA")))
            cache[key] = a
        t = a.to(device, non_blocking=True).permute(2, 0, 1).float()
        if tuple(t.shape[-2:]) != tuple(hw):
            t = torch.nn.functional.interpolate(t[None], size=tuple(hw), mode="nearest")[0]
        n = torch.nn.functional.normalize(t[:3] / 127.5 - 1.0, dim=0)
        return n, t[3] > 127

    def _normal_prior_narrow_step(self, step, batch, outputs, metrics, pbar, gaussian_model, pl_module):
        """normal_prior_narrow_reg：窄角度看到的面元，法向拉向投影中心的單目法向先驗。"""
        c = self.config
        wgt = float(getattr(c, "normal_prior_narrow_reg", 0.0) or 0.0)
        if wgt <= 0:
            return
        k = int(getattr(c, "lambda_normal_interval", 1) or 1)
        if k > 1 and step % k != 0:
            return
        dcn = getattr(pl_module, "density_controller", None)
        S = getattr(dcn, "_shn_s", None); K = getattr(dcn, "_shn_k", None)
        X = gaussian_model.get_xyz
        N = X.shape[0]
        zmap = outputs.get("surf_depth"); vf = outputs.get("visibility_filter")
        if S is None or K is None or S.shape[0] != N or K.shape[0] != N or zmap is None or vf is None or vf.shape[0] != N:
            if not getattr(self, "_npn_warned", False):
                self._npn_warned = True
                print(f"⚠⚠ [normal-prior-narrow] 缺觀看方向統計（sh_narrow_kappa／sh_narrow_track 沒開？）或這一步沒有 surf_depth => 不算（step={step}）", flush=True)
            return
        name, gt = batch[1][0], batch[1][1]
        hw = tuple(gt.shape[-2:])
        pr = self._normal_prior_get(name, hw, X.device)
        if pr is None:
            return
        npr, m = pr
        cam = batch[0]
        from .geom_gate import quat_normals
        with torch.no_grad():
            p = torch.cat([X.detach().float(), torch.ones_like(X[:, :1], dtype=torch.float32)], 1) @ cam.world_to_camera.float()
            z = p[:, 2]
            H, W = hw
            u = (float(cam.fx) * p[:, 0] / z.clamp_min(1e-6) + float(cam.cx)) * (W / float(cam.width))
            v = (float(cam.fy) * p[:, 1] / z.clamp_min(1e-6) + float(cam.cy)) * (H / float(cam.height))
            ui = u.floor().long().clamp(0, W - 1); vi = v.floor().long().clamp(0, H - 1)
            inimg = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            zs = zmap.reshape(hw)[vi, ui]
            surf = (zs > 0) & ((z - zs).abs() <= float(c.normal_prior_narrow_tol) * z)
            R = torch.where(K >= 2, S.norm(dim=-1) / K.clamp_min(1e-6), torch.ones_like(K)).clamp(0, 1)
            r0 = float(c.normal_prior_narrow_r0)
            wn = ((R - r0) / max(1 - r0, 1e-6)).clamp(0, 1)
            sel = vf.reshape(-1).bool() & inimg & surf & m[vi, ui] & (wn > 0)
            idx = torch.nonzero(sel, as_tuple=True)[0]
        if idx.numel() < 50:
            return
        nrm = quat_normals(gaussian_model.get_rotations()[idx])
        prior = npr[:, vi[idx], ui[idx]].T
        cosv = (nrm * prior).sum(-1).abs()
        ww = wn[idx]
        loss = (ww * (1.0 - cosv)).sum() / ww.sum().clamp_min(1e-6)
        metrics["loss"] = metrics["loss"] + wgt * k * loss
        metrics["nprior_narrow"] = loss.detach()
        pbar["nprior_narrow"] = False
        if not getattr(self, "_npn_announced", False) or step % 2000 == 0:
            with torch.no_grad():
                print(f"[normal-prior-narrow] {'✅ 首次觸發 ' if not getattr(self, '_npn_announced', False) else ''}step={step}：窄角度、貼表面、有先驗的面元 {idx.numel():,}"
                      f"（畫面內 {int(vf.sum()):,}）｜w 中位 {float(ww.median()):.2f}｜與先驗夾角中位 {float(torch.rad2deg(torch.arccos(cosv.detach().clamp(0, 1))).median()):.1f}°｜loss {float(loss):.4f}", flush=True)
            self._npn_announced = True

    def _normal_prior_step(self, step, batch, outputs, metrics, pbar):
        """單目法向先驗的 loss（config.normal_prior_*）；不是完整路徑步、沒有先驗或像素太少就不動 loss。"""
        c = self.config
        w = float(getattr(c, "normal_prior_reg", 0.0) or 0.0)
        if w <= 0 or step < int(getattr(c, "normal_prior_from_iter", 0) or 0):
            return
        k = int(getattr(c, "lambda_normal_interval", 1) or 1)
        if k > 1 and step % k != 0:
            return
        rn = outputs.get("rend_normal")
        if rn is None:
            if not getattr(self, "_np_warned", False):
                self._np_warned = True
                print(f"⚠⚠ [normal-prior] 這一步沒有 rend_normal（沒走完整路徑？lambda_normal 是 0？）=> 不算（step={step}）", flush=True)
            return
        name, gt = batch[1][0], batch[1][1]
        hw = tuple(gt.shape[-2:])
        pr = self._normal_prior_get(name, hw, rn.device)
        if pr is None:
            return
        npr, m = pr
        if getattr(c, "block_mask_dir", ""):
            bm = self._block_mask_get(name, hw, rn.device)
            if bm is not None:
                m = m & (bm == 1)
        al = outputs.get("rend_alpha")
        if al is not None:
            m = m & (al.reshape(hw).detach() > 0.5)
        n = int(m.sum())
        if n < 100:
            return
        rnn = torch.nn.functional.normalize(rn.reshape(3, *hw), dim=0)
        cos = (rnn * npr).sum(0).abs()
        loss = (1.0 - cos)[m].mean()
        wd = float(getattr(c, "normal_prior_depth", 0.0) or 0.0)
        total = loss
        if wd > 0:
            sn = outputs.get("surf_normal")
            if sn is None:
                if not getattr(self, "_npd_warned", False):
                    self._npd_warned = True
                    print(f"⚠⚠ [normal-prior] normal_prior_depth={wd} 但這一步沒有 surf_normal（lambda_normal 是 0？）=> 深度法向那項不算（step={step}）", flush=True)
            else:
                snn = torch.nn.functional.normalize(sn.reshape(3, *hw), dim=0)
                cos_s = (snn * npr).sum(0).abs()
                loss_s = (1.0 - cos_s)[m].mean()
                total = loss + wd * loss_s
                metrics["nprior_depth"] = loss_s.detach()
                pbar["nprior_depth"] = False
                if not getattr(self, "_npd_announced", False) or step % 2000 == 0:
                    with torch.no_grad():
                        deg_s = torch.rad2deg(torch.arccos(cos_s[m].clamp(0, 1)))
                    print(f"[normal-prior-depth] {'✅ 首次觸發' if not getattr(self, '_npd_announced', False) else '　'} step={step}："
                          f"深度法向對先驗夾角中位 {float(deg_s.median()):.1f}°、loss {float(loss_s):.4f}（權重 {w}×{k}×{wd}）", flush=True)
                    self._npd_announced = True
        metrics["loss"] = metrics["loss"] + w * k * total
        metrics["nprior"] = loss.detach()
        pbar["nprior"] = False
        if not getattr(self, "_np_announced", False) or step % 2000 == 0:
            with torch.no_grad():
                deg = torch.rad2deg(torch.arccos(cos[m].clamp(0, 1)))
            print(f"[normal-prior] {'✅ 首次觸發' if not getattr(self, '_np_announced', False) else '　'} step={step}：先驗像素 {n / (hw[0] * hw[1]):.3f}、"
                  f"渲染法向對先驗夾角中位 {float(deg.median()):.1f}°、loss {float(loss):.4f}（權重 {w}×{k}；缺檔 {len(getattr(self, '_np_miss', ()))} 張）", flush=True)
            self._np_announced = True

    def _depth_cap_step(self, step, batch, outputs, metrics, pbar):
        """逐貢獻深度上限的 loss（config.depth_cap_*）；這一步沒有上限圖或渲染器沒交出 rend_cap 就不動 loss。"""
        cap = getattr(self, "_cap_cur", None)
        if cap is None:
            return
        c = self.config
        w = float(c.depth_cap_reg); k = int(getattr(c, "depth_cap_interval", 1) or 1)
        B = outputs.get("rend_cap")
        if B is None:
            if not getattr(self, "_cap_warned2", False):
                self._cap_warned2 = True
                print(f"⚠⚠ [depth-cap] 渲染器沒有交出 rend_cap（光柵器沒重編？這一步沒走完整路徑？）=> 不算（step={step}）", flush=True)
            return
        B = B.reshape(B.shape[-2:])
        on = cap > 0
        n = on.sum().clamp_min(1)
        loss = (B * on).sum() / n
        metrics["loss"] = metrics["loss"] + w * k * loss
        metrics["depth_cap"] = loss.detach()
        pbar["depth_cap"] = False
        if not getattr(self, "_cap_announced", False) or step % 2000 == 0:
            with torch.no_grad():
                hit = float(((B > 1e-4) & on).sum() / n)
            print(f"[depth-cap] {'✅ 首次觸發' if not getattr(self, '_cap_announced', False) else '　'} step={step}：設了上限的像素 {float(on.float().mean()):.3f}、"
                  f"其中有貢獻落在上限後面（B > 1e-4）{hit:.3f}、B 平均 {float(loss):.5f}（上限＝先驗深度 x {1 + float(c.depth_cap_margin):.3f}；權重 {w}×{k}）", flush=True)
            self._cap_announced = True

    def _see_through_step(self, step, batch, outputs, metrics, pbar):
        """單側「不能看穿表面」（config.depth_see_through_*）；條件不符就不動 loss。"""
        c = self.config
        w = float(getattr(c, "depth_see_through_reg", 0.0))
        k = int(getattr(c, "depth_see_through_interval", 1) or 1)
        if w <= 0 or step < int(getattr(c, "depth_see_through_from_iter", 0)) or (k > 1 and step % k != 0):
            return
        m = getattr(self, "_bm_cur", None)
        inv = batch[2] if len(batch) > 2 else None
        if isinstance(inv, tuple):
            inv = inv[0]
        if m is None or inv is None or "surf_depth" not in outputs or "rend_alpha" not in outputs:
            if not getattr(self, "_st_warned", False):
                self._st_warned = True
                print(f"⚠⚠ [see-through] 拿不到 {'遮罩' if m is None else '單目深度' if inv is None else '完整路徑的 surf_depth／rend_alpha'}"
                      f" => 這一步不算（step={step}）", flush=True)
            return
        loss, st = see_through_loss(outputs["rend_alpha"], outputs["surf_depth"], inv.to(m.device), m == 1, float(c.depth_see_through_margin),
                                    float(getattr(c, "depth_see_through_hole", 1.0)), float(getattr(c, "depth_see_through_deeper", 1.0)))
        metrics["loss"] = metrics["loss"] + w * k * loss
        metrics["see_thru"] = loss.detach()
        pbar["see_thru"] = False
        if not getattr(self, "_st_announced", False) or step % 2000 == 0:
            print(f"[see-through] {'✅ 首次觸發' if not getattr(self, '_st_announced', False) else '　'} step={step}：A 像素 {st['A']:.3f}、"
                  f"其中 α<0.5 {st['holes']:.3f}、看穿（深於單目 {1 + c.depth_see_through_margin:.2f} 倍）{st['deeper']:.3f}；loss {float(loss):.4f}（權重 {w}×{k}"
                  f"；補洞項 ×{getattr(c, 'depth_see_through_hole', 1.0)}、看穿項 ×{getattr(c, 'depth_see_through_deeper', 1.0)}）", flush=True)
            self._st_announced = True

    def vrs_skip(self, name, gt, step: int):
        """★ 2026-11-08 渲染前呼叫：決定本步保留哪些 tile => 光柵器要略過的像素（uint8 [H*W]，1＝略過）；不跳 => None。"""
        self._vrs_cur = None
        c = self.config
        mode = str(getattr(c, "vrs_mode", "") or "")
        if not mode or step < int(getattr(c, "vrs_from_iter", 3000)):
            return None
        from . import vrs as V
        T = int(getattr(c, "vrs_tile", 16))
        H, W = int(gt.shape[-2]), int(gt.shape[-1])
        Ht, Wt = -(-H // T), -(-W // T)
        keep, kmin = float(c.vrs_keep), float(c.vrs_min_keep)
        sel = None                                                            # 參加抽樣的 tile（None＝全部）
        if bool(getattr(c, "vrs_scored_only", False)):
            cache = self.__dict__.setdefault("_vrs_sel", {})
            sel = cache.get((name, H, W))
            if sel is None:
                m = self._block_mask_get(name, (H, W), gt.device) if getattr(c, "block_mask_dir", "") else None
                sel = torch.ones((Ht, Wt), dtype=torch.bool, device=gt.device) if m is None else (V.tile_mean((m == 0).float(), T) < 1.0)
                cache[(name, H, W)] = sel
        if mode == "random":
            sc = None
        elif mode == "error":
            sc = self.__dict__.setdefault("_vrs_err", {}).get((name, H, W))
            if sc is None:
                self._vrs_cur = {"name": name, "full": True}
                return None
        elif mode == "texture":
            cache = self.__dict__.setdefault("_vrs_tex", {})
            sc = cache.get((name, H, W))
            if sc is None:
                g = gt if gt.is_floating_point() else gt.float() / 255.0
                sc = cache[(name, H, W)] = V.texture_score(g, T).half()
        else:
            raise ValueError(f"vrs_mode 只能是 random／error／texture（收到 {mode!r}）")
        if sel is None:
            pi = torch.full((Ht, Wt), keep, device=gt.device) if sc is None else V.keep_probs(sc.float(), keep, kmin)
        else:
            pi = torch.ones((Ht, Wt), device=gt.device)
            if bool(sel.any()):
                pi[sel] = torch.full_like(pi[sel], keep) if sc is None else V.keep_probs(sc.float()[sel], keep, kmin)
        kt = torch.rand((Ht, Wt), device=gt.device) < pi
        wt = (1.0 / pi) if bool(getattr(c, "vrs_reweight", True)) else torch.ones_like(pi)
        self._vrs_cur = {"name": name, "keep_t": kt, "w_t": wt, "pi": pi, "T": T, "sel": sel}
        return (~V.tile_to_pix(kt, H, W, T)).to(torch.uint8).contiguous().view(-1)

    def _vrs_apply(self, step, batch, outputs):
        """跳過的像素：GT 換成 detach 的渲染（loss 與梯度 0）；保留的：梯度乘 1/π。error 模式順便記這張的逐 tile L1。"""
        from . import vrs as V
        cur = getattr(self, "_vrs_cur", None)
        self._vrs_cur = None
        if cur is None:
            return batch, outputs
        name, gt = batch[1][0], batch[1][1]
        gtf = gt if gt.is_floating_point() else gt.float() / 255.0
        r = outputs["render"]
        H, W = int(r.shape[-2]), int(r.shape[-1])
        c = self.config
        T = int(getattr(c, "vrs_tile", 16))
        if str(getattr(c, "vrs_mode", "")) == "error":
            e = V.tile_mean((r.detach() - gtf).abs().mean(0), T).half()
            mem = self.__dict__.setdefault("_vrs_err", {})
            old = mem.get((name, H, W))
            if old is not None and "keep_t" in cur:
                e = torch.where(cur["keep_t"], e, old)
            mem[(name, H, W)] = e
        if "keep_t" not in cur:
            return batch, outputs
        kp = V.tile_to_pix(cur["keep_t"], H, W, T)[None]
        wp = V.tile_to_pix(cur["w_t"], H, W, T)[None].to(r.dtype)
        out = dict(outputs)
        out["render"] = torch.where(kp, V.scale_grad(r, wp), r.detach())
        g2 = torch.where(kp, gtf, r.detach().to(gtf.dtype))
        batch = (batch[0], (name, g2) + tuple(batch[1][2:])) + tuple(batch[2:])
        st = self.__dict__.setdefault("_vrs_stat", [0, 0.0, 0.0, 0.0, 0.0])
        st[0] += 1; st[1] += float(kp.float().mean()); st[2] += float(cur["pi"].min())
        sl = cur.get("sel")
        if sl is not None and bool(sl.any()):
            st[3] += float(cur["keep_t"][sl].float().mean()); st[4] += float(sl.float().mean())
        first = not getattr(self, "_vrs_announced", False)
        if first or step % 2000 == 0:
            self._vrs_announced = True
            print(f"[vrs] {'✅ 首次觸發' if first else '　'} step {step}：模式 {c.vrs_mode}、目標保留 {c.vrs_keep:g}（下限 {c.vrs_min_keep:g}、"
                  f"{'梯度 ×1/π' if c.vrs_reweight else '不補權重'}）｜近 {st[0]} 步平均保留像素 {st[1] / max(st[0], 1):.3f}、π 最小 {st[2] / max(st[0], 1):.2f}"
                  + (f"｜只算計分 tile：參加抽樣 {st[4] / st[0]:.3f}、其中保留 {st[3] / st[0]:.3f}" if st[4] > 0 else ""), flush=True)
            self._vrs_stat = [0, 0.0, 0.0, 0.0, 0.0]
        return batch, out

    def get_train_metrics(self, pl_module, gaussian_model, step: int, batch, outputs) -> Tuple[Dict[str, Any], Dict[str, bool]]:
        self._bm_cur = None
        if float(getattr(self.config, "rgb_huber_delta", 0.0) or 0.0) > 0:
            self._huber_update(pl_module, step)
        if bool(getattr(self.config, "rgb_csg", False)) and not getattr(self, "_csg_on", False):
            self._csg_on = True
            self._csg_install(step)
        if getattr(self.config, "block_mask_dir", ""):
            batch, outputs = self._block_mask_apply(pl_module, step, batch, outputs)
        if getattr(self, "_vrs_cur", None) is not None:
            batch, outputs = self._vrs_apply(step, batch, outputs)
        if getattr(self.config, "exposure_comp", False):
            outputs = self._exposure_apply(step, batch, outputs)
        metrics, pbar = super().get_train_metrics(pl_module, gaussian_model, step, batch, outputs)
        self._see_through_step(step, batch, outputs, metrics, pbar)
        self._depth_cap_step(step, batch, outputs, metrics, pbar)
        self._normal_prior_step(step, batch, outputs, metrics, pbar)
        self._normal_prior_narrow_step(step, batch, outputs, metrics, pbar, gaussian_model, pl_module)
        self._sea_front_step(step, batch, outputs, metrics, pbar)
        _w2 = float(getattr(self.config, "rgb_l2_weight", 0.0) or 0.0)
        if _w2 > 0:
            _gt = batch[1][1]
            _gt = _gt if _gt.is_floating_point() else _gt.float() / 255.0
            _l2 = ((outputs["render"] - _gt) ** 2).mean()        # 遮罩 C 像素兩邊都是 detach 的渲染 => 差 0
            metrics["loss"] = metrics["loss"] + (1.0 - self.config.lambda_dssim) * _w2 * _l2
            metrics["l2"] = _l2.detach()
            pbar["l2"] = False
            if not getattr(self, "_l2_announced", False):
                self._l2_announced = True
                print(f"[rgb-l2] ✅ 首次觸發 step={step}：L1 之外加 (1−λ)×{_w2}×L2，本步 L2 {float(_l2):.5f}", flush=True)
        if getattr(self.config, "exposure_comp", False) and step >= self.config.exposure_from_iter:
            with torch.no_grad():
                la = self.ex_logit - self.ex_logit.mean()
                metrics["ex_std"] = la.std()
                pbar["ex_std"] = False

        opacities = gaussian_model.get_opacities().squeeze(-1)  # [N], activated in (0, 1)
        non_immune = opacities.detach() <= self.config.immune_opacity_threshold
        _rv = None
        if bool(getattr(self.config, "reg_visible_only", False)):
            _vf = outputs.get("visibility_filter") if isinstance(outputs, dict) else None
            if _vf is not None and _vf.shape[0] == opacities.shape[0]:
                _rv = _vf.reshape(-1).bool()
                if not getattr(self, "_rv_announced", False) or step % 2000 == 0:
                    print(f"[reg-visible] {'✅ 首次觸發 ' if not getattr(self, '_rv_announced', False) else ''}step={step}：逐顆正則只算畫面內 {int(_rv.sum()):,}／{_rv.numel():,} 顆"
                          f"（{100 * float(_rv.float().mean()):.1f}%）", flush=True)
                    self._rv_announced = True
            elif not getattr(self, "_rv_warned", False):
                self._rv_warned = True
                print("⚠⚠ [reg-visible] 拿不到 visibility_filter（或長度不符）=> 這一步照舊對全部顆粒算正則", flush=True)
        _oreg_w = self.config.opacity_reg
        if 0 <= self.config.opacity_reg_until_iter <= step:
            _oreg_w = 0.0      # 收割期只移除 L1 下壓力，光度梯度照常（見 config docstring）
        # ★ 11-21 #3＋#6＋#7：融合路徑（opacity L1 權重 0、模型沒有預先啟用時）；熵在下面與方向／閘門一起算
        _fr = bool(getattr(self.config, "fused_reg", False)) and _oreg_w == 0 \
            and getattr(getattr(gaussian_model, "scale_activation", None), "__name__", "") == "scale_activation" \
            and getattr(getattr(gaussian_model, "opacity_activation", None), "__name__", "") == "opacity_activation"
        if _fr:
            if not getattr(self, "_fr_announced", False):
                self._fr_announced = True
                print(f"[fused-reg] ✅ 首次觸發 step={step}：逐顆熵＋尺度融合（softplus 閉式、尺度不 abs）、opacity L1（權重 0）不算、遮罩合成用 where", flush=True)
            opacity_reg = torch.zeros((), dtype=opacities.dtype, device=opacities.device)
            scale_reg = None                                  # 在熵那段一起算
            _rvf = _rv.to(opacities.dtype) if _rv is not None else None
        elif _rv is None:
            if bool(non_immune.any()):
                opacity_reg = opacities[non_immune].mean()        # |opacity| == opacity in (0,1)
            else:
                opacity_reg = opacities.sum() * 0.0               # grad-safe zero
            scale_reg = gaussian_model.get_scales().abs().mean()
        else:
            # ★ 11-18 加速：用權重平均取代布林索引（布林索引＝每次一個 GPU→CPU 同步；數值同義，只差浮點加總順序）
            _rvf = _rv.to(opacities.dtype)
            _niw = non_immune.to(opacities.dtype) * _rvf
            opacity_reg = (opacities * _niw).sum() / _niw.sum().clamp_min(1.0)
            _sc = gaussian_model.get_scales().abs()
            scale_reg = (_sc * _rvf[:, None]).sum() / (_rvf.sum().clamp_min(1.0) * _sc.shape[1])

        _srw = float(self.config.scale_reg)
        _srp = float(getattr(self.config, "scale_reg_res_pow", 0.0) or 0.0)
        if _srp > 0:
            _rs = float(getattr(pl_module, "_res_now", 1.0) or 1.0)
            if _rs < 1.0:
                _srw = _srw * _rs ** _srp
            if getattr(self, "_srres_last", None) != _rs:
                self._srres_last = _rs
                print(f"[scale-reg-res] {'✅ 首次觸發 ' if not getattr(self, '_srres_announced', False) else ''}step={step}：訓練解析度 x{_rs:g} => 尺度正則 {float(self.config.scale_reg):g} x {_rs:g}^{_srp:g} = {_srw:.6g}", flush=True)
                self._srres_announced = True
        if not _fr:
            metrics["loss"] = metrics["loss"] \
                + _oreg_w * opacity_reg \
                + _srw * scale_reg

        _under = getattr(getattr(pl_module, "density_controller", None), "_sfm_under", None) \
            if bool(getattr(self.config, "vis_gate_need_under", False)) else None
        _gate = self._geom_gate_step(gaussian_model, step, batch, metrics, pbar, opacities, under=_under)
        if _gate is not None and float(getattr(self.config, "geom_gate_down_reg", 0.0)) > 0 and not bool(_gate.all()):
            # 閘門外：-log(1-o) = softplus(logit)，對 logit 的梯度＝o（飽和也推得動）；除以 N＝與熵同尺度（全體平均）
            _raw = gaussian_model.opacities.reshape(-1)
            _dn = torch.nn.functional.softplus(_raw[~_gate]).sum() / _raw.shape[0]
            metrics["loss"] = metrics["loss"] + float(self.config.geom_gate_down_reg) * _dn
            metrics["gate_dn"] = _dn.detach()
            pbar["gate_dn"] = False

        self._surf_step(gaussian_model, step, metrics, pbar, opacities)

        _ew, _side, _phase = self._entropy_mode(step)
        if _phase == "r2" and not getattr(self, "_ent_r2_announced", False):
            self._ent_r2_announced = True
            print(f"[opacity-entropy] ✅ step={step} 第二輪：只往 0 推、權重={_ew:g}{'（熵全關）' if _ew <= 0 else ''}", flush=True)
        if _phase == "both" and _ew > 0 and not getattr(self, "_ent_both_announced", False):
            self._ent_both_announced = True
            print(f"[opacity-entropy] ✅ step={step} 單向（down）改回雙向，權重={_ew:g}", flush=True)
        _ent_on = _ew > 0 and step >= int(getattr(self.config, "opacity_entropy_from_iter", 0))
        if _fr:
            # ★ 11-21 融合：熵遮罩＝畫面內權重 x 方向（down：x < 0 <=> o < 0.5）x 閘門外不往 1 推
            if _side not in ("down", "both"):
                raise ValueError(f"opacity_entropy_side={_side!r}（只接受 both／down）")
            _x = gaussian_model.gaussians["opacities"].reshape(-1)
            _w = _rvf if _rv is not None else torch.ones_like(_x)
            _m = _w
            if _ent_on:
                if _side == "down":
                    _m = _m * (_x.detach() < 0).to(_x.dtype)
                if _gate is not None:
                    _m = _m * (~((_x.detach() >= 0) & ~_gate)).to(_x.dtype)
            _H, scale_reg = _FusedPerGaussianReg.apply(_x, gaussian_model.gaussians["scales"], _w.detach(), _m.detach(), bool(_ent_on))
            metrics["loss"] = metrics["loss"] + _srw * scale_reg
            if _ent_on:
                metrics["loss"] = metrics["loss"] + _ew * _H
                metrics["op_ent"] = _H.detach()
                pbar["op_ent"] = False
            _ent_on = False                                    # 下面的原寫法不再算
        if _ent_on:
            _o = opacities.clamp(1e-6, 1 - 1e-6)
            _Hi = -(_o * torch.log(_o) + (1 - _o) * torch.log(1 - _o))
            if _side == "down":
                _Hi = _Hi * (_o.detach() < 0.5)
            elif _side != "both":
                raise ValueError(f"opacity_entropy_side={_side!r}（只接受 both／down）")
            if _gate is not None:
                _Hi = _Hi * ~((_o.detach() >= 0.5) & ~_gate)      # ★ 10-29 閘門外不給往 1 推（往 0 那半照舊）
            _H = _Hi.mean() if _rv is None else (_Hi * _rvf).sum() / _rvf.sum().clamp_min(1.0)
            metrics["loss"] = metrics["loss"] + _ew * _H
            metrics["op_ent"] = _H.detach()
            pbar["op_ent"] = False
            if not getattr(self, "_ent_announced", False):
                self._ent_announced = True
                _od = _o.detach()
                print(f"[opacity-entropy] ✅ 首次觸發 step={step} 權重={_ew:g} 方向={_side}  H={float(_H):.4f}  "
                      f"o∈(0.1,0.9) 佔 {100 * float(((_od > 0.1) & (_od < 0.9)).float().mean()):.1f}%", flush=True)

        # ★ 2026-10-16 GaussianSpa 式軟投影（renderer.trim_soft_rho；狀態掛在模型上）：支撐外的顆粒拉向 opacity 0
        _rho = float(getattr(getattr(pl_module, "renderer", None), "trim_soft_rho", 0.0) or 0.0)
        _st = getattr(gaussian_model, "_trim_state", None)
        if _rho != 0 and _st and _st.get("off") is not None:
            _off = _st["off"]; _lam = _st["lam"]
            if _off.shape[0] == opacities.shape[0] and bool(_off.any()):
                _spa = 0.5 * _rho * ((opacities[_off] + _lam[_off]) ** 2).sum() / opacities.shape[0]
                metrics["loss"] = metrics["loss"] + _spa
                metrics["spa"] = _spa.detach()
                pbar["spa"] = False
                if not getattr(self, "_spa_announced", False):
                    self._spa_announced = True
                    print(f"[trim-soft] ✅ 首次觸發 step={step}：支撐外 {int(_off.sum()):,} 顆被拉向 opacity {'0' if _rho > 0 else '1（rho<0 反向）'}，rho={_rho:g}，"
                          f"支撐外 o 中位 {float(opacities[_off].median()):.3f}", flush=True)

        metrics["op_reg"] = opacity_reg.detach()
        metrics["sc_reg"] = scale_reg.detach()
        pbar["op_reg"] = False
        pbar["sc_reg"] = False
        return metrics, pbar
