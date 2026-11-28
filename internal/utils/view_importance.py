"""★ 2026-11-29 第二輪自主研究 方向 2：訓練視角的不偏重要性抽樣（成本感知）。

理論（SGD 的變異數－成本）：每步抽視角 v 的機率 p_v，loss 乘 w_v = 1/(N p_v) => 期望的目標函數不變（不像 vwa 改了目標、餓死接縫）。
  固定步數的梯度變異數最小：p ∝ |g_v|；單位時間的變異數最小：p ∝ |g_v| / sqrt(c_v)（c＝該視角的配對數＝每步成本）。
  前提量測（tools/probe/view_importance_1129.py，最終版、b1／b4）：|g| p10／p90 = 0.17～0.23／1.8～2.3 倍平均；
  p ∝ |g|/sqrt(c) 的單位時間變異數 x0.45（b1）／x0.68（b4）、每步成本 x0.83／x0.91；loss 當代理只有 x0.94～0.97（不能用 loss）。
做法：每個視角記 |g|（位置梯度範數，除掉 w 還原成沒加權的）與 c（lean 步的配對數）的指數平均；每個 epoch 開頭重算 p，
  混一份均勻（eps）避免餓死與估計過時；w 夾在 clip 內（夾了就有一點偏，換穩定）。
⚠ Adam 逐參數正規化：w 的大小有一部分被抹掉 => 實際上比 SGD 更接近「多看梯度大的視角」；這是方向 2 的主要風險，由臂決定。
"""
import torch


class ViewImportance:
    def __init__(self, names, mode: str = "gc", eps: float = 0.3, clip=(0.25, 4.0), ema: float = 0.3):
        if mode not in ("g", "gc"):
            raise ValueError(f"view_importance 只接受 g／gc（收到 {mode!r}）")
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.N = len(self.names)
        self.mode, self.eps, self.clip, self.ema = mode, float(eps), (float(clip[0]), float(clip[1])), float(ema)
        self.g = torch.zeros(self.N, dtype=torch.float64)
        self.c = torch.zeros(self.N, dtype=torch.float64)
        self.seen_g = torch.zeros(self.N, dtype=torch.bool)
        self.seen_c = torch.zeros(self.N, dtype=torch.bool)
        self.p = torch.full((self.N,), 1.0 / max(self.N, 1), dtype=torch.float64)
        self.epochs = 0

    def epoch_weights(self):
        """每個 epoch 開頭：用目前的估計重算 p（還沒看過的視角用已看過的平均）。回傳給 epoch_order 的權重（已正規化）。"""
        g = self.g.clone(); c = self.c.clone()
        if bool(self.seen_g.any()):
            g[~self.seen_g] = g[self.seen_g].mean()
        else:
            g[:] = 1.0
        if bool(self.seen_c.any()):
            c[~self.seen_c] = c[self.seen_c].mean()
        else:
            c[:] = 1.0
        s = g / c.clamp_min(1e-12).sqrt() if self.mode == "gc" else g
        s = s.clamp_min(1e-12)
        p = (1 - self.eps) * s / s.sum() + self.eps / self.N
        self.p = p / p.sum()
        self.epochs += 1
        if self.epochs <= 3 or self.epochs % 5 == 0:
            w = (1.0 / (self.N * self.p)).clamp(*self.clip)
            ec = float((self.p * c).sum() / c.mean())
            print(f"[view-is] epoch {self.epochs}（{self.mode}，eps {self.eps:g}）：看過 {int(self.seen_g.sum())}／{self.N}｜"
                  f"p 最大／最小 = {float(self.p.max() * self.N):.2f}／{float(self.p.min() * self.N):.2f} 倍均勻｜"
                  f"w 被夾 {100 * float(((1.0 / (self.N * self.p)) > self.clip[1]).float().mean()):.1f}%｜每步成本期望 x{ec:.3f}", flush=True)
        return self.p.float()

    def weight(self, name) -> float:
        i = self.index.get(name)
        if i is None:
            return 1.0
        return float(min(max(1.0 / (self.N * float(self.p[i])), self.clip[0]), self.clip[1]))

    def update(self, name, gnorm: float, cost=None):
        i = self.index.get(name)
        if i is None:
            return
        if gnorm is not None and gnorm == gnorm and gnorm > 0:
            self.g[i] = gnorm if not self.seen_g[i] else (1 - self.ema) * self.g[i] + self.ema * gnorm
            self.seen_g[i] = True
        if cost is not None and cost == cost and cost > 0:
            self.c[i] = cost if not self.seen_c[i] else (1 - self.ema) * self.c[i] + self.ema * cost
            self.seen_c[i] = True


CURRENT = None          # DataModule 建好之後放這裡；LightningModule 的 training_step 讀它
