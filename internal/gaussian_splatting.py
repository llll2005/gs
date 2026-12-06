import os.path
import queue
import threading
import traceback
from typing import Tuple, List, Dict, Union, Any, Callable, Optional
from typing_extensions import Self

import time
import os
import torch
import torch.optim
import torchvision
import wandb
import csv
from lightning.pytorch.core.module import MODULE_OPTIMIZERS
from lightning.pytorch import LightningDataModule, LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler, LRSchedulerPLType, STEP_OUTPUT
import lightning.pytorch.loggers

import internal.mp_strategy
from internal.viewer.training_viewer import TrainingViewer
from internal.configs.light_gaussian import LightGaussian

from internal.models.gaussian import Gaussian, GaussianModel
from internal.models.vanilla_gaussian import VanillaGaussian
from internal.renderers import Renderer, VanillaRenderer, RendererConfig
from internal.metrics.metric import Metric
from internal.metrics.vanilla_metrics import VanillaMetrics
from internal.density_controllers.density_controller import DensityController
from internal.density_controllers.vanilla_density_controller import VanillaDensityController
from internal.initializers.gaussian_initializer import Initializer
from jsonargparse import lazy_instance

from internal.utils.sh_utils import eval_sh
from internal.utils.graphics_utils import store_ply


# ── 逐段成本計時（預設關閉；`CITYGS_STEP_PROFILE=1` 開啟）────────────────────────
# 為什麼要在**真實迴圈**裡量，而不是再寫一個微基準：
#   `tools/vram_pressure.py` 臂 A 量到 render+backward+optimizer ≈ 155 ms/百萬顆 + **21 ms**
#   固定成本，而 ledger 68 個跑次擬合的全訓練是 `178.9 + 100.5*N`（§11.18）
#   => 那 **158 ms 的固定成本活在微基準涵蓋不到的地方**，只能在真實迴圈裡抓。
# 三個踩過的坑（`tools/step_breakdown.py` 的 docstring 有完整版）：
#   1 cProfile 把非同步工作記到下一個同步點 => `.to()` 看起來 0.17 秒，其實在等光柵化
#   2 40 步的視窗被「只跑一次」的 trim pass 佔掉 80% => 週期性事件必須按頻率攤平
#   3 跨跑次比 wall time 的噪音約 5% => 小於 10% 的差異量不出來
# 做法：**CUDA event 記時間戳（不強制同步、不破壞重疊）+ 同時記 wall clock**。
#   兩者的差就是 CPU 側的阻塞（dataloader、H2D 搬運）—— 那正是「是不是搬運」的答案。
class _StepProfiler:
    def __init__(self):
        self.on = os.environ.get("CITYGS_STEP_PROFILE", "") not in ("", "0")
        self.gpu = {}          # 段落 -> 累計 GPU ms
        self.cpu = {}          # 段落 -> 累計 wall ms
        self.count = {}        # 段落 -> 觸發次數（週期性事件要用它攤平）
        self.steps = 0
        self.warm = None
        self.real_step_ms = 0.0
        self._step_t0 = None
        self._marks = []       # [(名稱, cuda_event, perf_counter)]
        self._prev_end = None  # 上一步結束的 wall 時間 => 迴圈外的開銷
        # 逐段 VRAM（2026-09-17）：每個標記點讀 max_memory_allocated 後 reset_peak => 得到「段內峰值配置」
        #   ⚠ 只在 profiler 開啟時；reset 會讓台帳的「峰值實佔」只剩最後一段 => 這類跑次的台帳 VRAM 不可引用
        self.pk_alloc = {}     # 段落 -> 段內峰值配置 MiB（取最大）
        self.pk_resv = {}      # 段落 -> 段末保留 MiB（取最大）
        self.global_pk = 0.0   # 全程最大段內峰值配置 MiB（不被 reset 影響）
        # ★ 11-13 規格 5 §1：依步型分帳（步型＝這一步光柵器走 lean／dist／full，加「增生事件」；由 end_step(cls) 帶進來）
        self._cur_cls = None   # 目前這一步的步型（end_step 之後的收尾段 11／12 記到它）
        self._pending_out = None
        self.cls_seg = {}      # 步型 -> {段落 -> 累計 wall ms}
        self.cls_n = {}        # 步型 -> 步數
        self.cls_real = {}     # 步型 -> 累計真實步時間（同 real_step_ms 的定義）
        self.sub = {}          # 「其中」項：段落 -> [累計 wall ms, 次數]（已含在別的段落裡，不另加總）

    WARMUP = int(os.environ.get("CITYGS_STEP_PROFILE_WARMUP", "20"))

    def start_step(self):
        if not self.on:
            return
        import time
        now = time.perf_counter()
        self._step_t0 = self._prev_end if self._prev_end is not None else now
        if self._prev_end is not None:
            self._acc("0 迴圈外（dataloader/Lightning）", None, (now - self._prev_end) * 1e3, cls=False)
            self._pending_out = (now - self._prev_end) * 1e3     # 步型要等這一步跑完才知道 => end_step 再記進分帳
        self._marks = []
        self.mark("__begin__")
        if self._prev_end is not None:          # __begin__ 讀到的峰值 = 上一步結束到這裡（迴圈外）
            self._accmem("0 迴圈外（dataloader/Lightning）", self._marks[0][3], self._marks[0][4])

    def mark(self, name):
        """⚠ 這裡**必須同步**，否則歸屬是歪的。

        CUDA 呼叫是非同步的：CPU 會跑在 GPU 前面，所以早期段落的 event 差很小
        （GPU 還沒開始做），後面的段落把前面的等待全部吸走。實測（N=338k，不同步）：
            forward  GPU 25.93 / wall 23.37      backward GPU 110.75 / wall **3.46**
        backward 的 wall 只有 3.46 ms 是因為它只是把工作排進佇列就回來了，
        而它的 GPU 110.75 ms 其實含了 forward 與 loss 還沒做完的部分。
        這正是 cProfile 把 48 秒記在 `.to()` 上的同一個機制。
        => 每個標記點同步，換到正確的逐段歸屬。
        代價：**消除了 CPU/GPU 重疊**，所以各段之和會略高於真實步時間（報告裡另外印真實步時間）。
        """
        if not self.on:
            return
        import time
        torch.cuda.synchronize()
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        _a, _r = self._mem()
        self._marks.append((name, ev, time.perf_counter(), _a, _r))

    def _mem(self):
        """段內峰值配置與當下保留（MiB），讀完 reset 峰值統計。只在 profiler 開啟時被呼叫。"""
        a = torch.cuda.max_memory_allocated() / 2 ** 20
        r = torch.cuda.memory_reserved() / 2 ** 20
        torch.cuda.reset_peak_memory_stats()
        return a, r

    def _accmem(self, name, a, r):
        self.pk_alloc[name] = max(self.pk_alloc.get(name, 0.0), a)
        self.pk_resv[name] = max(self.pk_resv.get(name, 0.0), r)
        self.global_pk = max(self.global_pk, a)

    def end_step(self, cls=None):
        if not self.on:
            return
        import time
        self._cur_cls = cls if cls is not None else "?"
        self.mark("__end__")
        torch.cuda.synchronize()                       # 每步只同步一次
        for i in range(1, len(self._marks)):
            name, ev, t, a, r = self._marks[i]
            _pn, pev, pt, _pa, _pr = self._marks[i - 1]
            if name.startswith("__"):
                continue
            self._acc(name, pev.elapsed_time(ev), (t - pt) * 1e3)
            self._accmem(name, a, r)
        if self._pending_out is not None:
            _d = self.cls_seg.setdefault(self._cur_cls, {})
            _d["0 迴圈外（dataloader/Lightning）"] = _d.get("0 迴圈外（dataloader/Lightning）", 0.0) + self._pending_out
            self._pending_out = None
        self.steps += 1
        self.cls_n[self._cur_cls] = self.cls_n.get(self._cur_cls, 0) + 1
        _now = time.perf_counter()
        if self._step_t0 is not None:
            self.real_step_ms += (_now - self._step_t0) * 1e3
            self.cls_real[self._cur_cls] = self.cls_real.get(self._cur_cls, 0.0) + (_now - self._step_t0) * 1e3
        self._prev_end = _now
        if self.warm is None and self.steps == self.WARMUP:   # ⚠ 只能做一次：
        # 重置後 steps 歸零，少了 `self.warm is None` 就會每 WARMUP 步再重置一遍，
        # steps 永遠到不了報告門檻（實測 250 次迴圈後 steps 只有 10）。
            # 前 WARMUP 步含一次性成本（起始 trim 掃全部 284 台相機、CUDA/cuDNN 初始化）。
            # 記憶 `feedback_measure_before_explaining`：40 步的視窗被只跑一次的 trim 佔掉 80%
            # => 把它們單獨留一份，然後歸零重算穩態。
            self.warm = {"gpu": dict(self.gpu), "cpu": dict(self.cpu),
                         "count": dict(self.count), "steps": self.steps,
                         "pk_alloc": dict(self.pk_alloc), "pk_resv": dict(self.pk_resv)}
            self.pk_alloc, self.pk_resv = {}, {}   # 穩態另計（暖機含起始 trim 的一次性峰值）
            self.gpu, self.cpu, self.count, self.steps = {}, {}, {}, 0
            self.real_step_ms = 0.0
            self.cls_seg, self.cls_n, self.cls_real, self.sub = {}, {}, {}, {}

    def _acc(self, name, gpu_ms, cpu_ms, cls=None):
        if gpu_ms is not None:
            self.gpu[name] = self.gpu.get(name, 0.0) + gpu_ms
        self.cpu[name] = self.cpu.get(name, 0.0) + cpu_ms
        self.count[name] = self.count.get(name, 0) + 1
        if cls is not False and self._cur_cls is not None:   # cls=False＝不進分帳（迴圈外由 end_step 補記）
            _d = self.cls_seg.setdefault(cls or self._cur_cls, {})
            _d[name] = _d.get(name, 0.0) + cpu_ms

    def sub_acc(self, name, cpu_ms):
        """「其中」項（已含在別的段落裡，例：迴圈外裡的 on_train_batch_end hooks）。"""
        if not self.on:
            return
        v = self.sub.setdefault(name, [0.0, 0])
        v[0] += cpu_ms; v[1] += 1

    def cls_report(self):
        """★ 11-13 規格 5 §1：依步型分帳的表（wall ms；收尾＝11 trim＋12 hook，記在同一步）。"""
        if not self.cls_n:
            return []
        L = []
        tot_steps = sum(self.cls_n.values())
        tot = {c: self.cls_real.get(c, 0.0) + sum(v for k, v in self.cls_seg.get(c, {}).items() if k.startswith(("11 ", "12 ")))
               for c in self.cls_n}
        T_all = sum(tot.values())
        def seg(c, pre):
            return sum(v for k, v in self.cls_seg.get(c, {}).items() if k.startswith(pre)) / max(self.cls_n[c], 1)
        L.append("依步型（wall ms／步；步型＝光柵器路徑 lean／dist（每 4 步）／full（法向＋上限＋閘門，每 8 步），＋增生事件＝density 每 densification_interval 步）")
        L.append(f"{'步型':<16} {'步數':>8} {'佔步數':>7} {'真實ms/步':>10} {'含收尾':>8} {'佔總時間':>8} | {'迴圈外':>7} {'forward':>8} {'loss':>6} {'backward':>9} {'density':>8} {'hooks':>6} {'optim':>6} {'trim':>6}")
        for c in sorted(self.cls_n, key=lambda c: -tot[c]):
            n = self.cls_n[c]
            L.append(f"{c:<16} {n:>8,} {100*n/tot_steps:>6.1f}% {self.cls_real.get(c,0)/n:>10.2f} {tot[c]/n:>8.2f} {100*tot[c]/max(T_all,1e-9):>7.1f}% | "
                     f"{seg(c,'0 '):>7.2f} {seg(c,'3 '):>8.2f} {seg(c,'4 '):>6.2f} {seg(c,'6 '):>9.2f} {seg(c,'7 '):>8.2f} {seg(c,'8 '):>6.2f} {seg(c,'9 '):>6.2f} {seg(c,'11 '):>6.2f}")
        L.append(f"{'（全部）':<16} {tot_steps:>8,} {'':>7} {sum(self.cls_real.values())/tot_steps:>10.2f} {T_all/tot_steps:>8.2f}")
        for k, (v, n) in sorted(self.sub.items()):
            L.append(f"  其中 {k}：{v/max(tot_steps,1):.2f} ms／步（{n:,} 次；已含在『迴圈外』裡）")
        return L

    def report(self, out_path, n_gaussians):
        if not self.on or self.steps == 0:
            return
        lines = []
        A = lines.append
        A(f"逐段成本（真實訓練迴圈，CUDA event + wall clock）")
        A(f"  穩態取樣 {self.steps:,} 步（已排除前 {self.WARMUP} 步的一次性成本）"
          f"   N = {n_gaussians:,}")
        if self.warm:
            w = sum(self.warm["cpu"].values())
            A(f"  暖機 {self.warm['steps']} 步共 {w/1e3:.2f} s"
              f"（含起始 trim 掃全部相機 + CUDA 初始化）=> 攤到 60,000 步是 {w/60000:.2f} ms/步")
        A("")
        A(f"{'段落':<34} {'GPU ms/步':>10} {'wall ms/步':>11} {'觸發次數':>9} "
          f"{'每次 wall ms':>12} {'佔 wall':>8} {'段內峰值配置MiB':>15} {'段末保留MiB':>12}")
        tot_cpu = sum(self.cpu.values()) / self.steps
        for k in sorted(self.cpu, key=lambda x: -self.cpu[x]):
            g = self.gpu.get(k, 0.0) / self.steps
            c = self.cpu[k] / self.steps
            n = self.count[k]
            A(f"{k:<34} {g:>10.2f} {c:>11.2f} {n:>9,} "
              f"{self.cpu[k]/max(n,1):>12.2f} {100*c/max(tot_cpu,1e-9):>7.1f}% "
              f"{self.pk_alloc.get(k, 0.0):>15.0f} {self.pk_resv.get(k, 0.0):>12.0f}")
        A(f"{'（各段之和·序列化）':<34} {sum(self.gpu.values())/self.steps:>10.2f} {tot_cpu:>11.2f}")
        A(f"{'（真實步時間·含重疊）':<34} {'':>10} {self.real_step_ms/self.steps:>11.2f}"
          f"   = {1000*self.steps/max(self.real_step_ms,1e-9):.2f} it/s")
        _cr = self.cls_report()
        if _cr:
            A("")
            lines.extend(_cr)
        if self.pk_alloc:
            A(f"  VRAM：穩態最大段內峰值配置 {max(self.pk_alloc.values()):,.0f} MiB（{max(self.pk_alloc, key=self.pk_alloc.get)}）"
              f"／最大段末保留 {max(self.pk_resv.values()):,.0f} MiB／全程含暖機 {self.global_pk:,.0f} MiB")
            if self.warm and self.warm.get("pk_alloc"):
                _w = self.warm["pk_alloc"]
                A(f"        暖機期最大段內峰值 {max(_w.values()):,.0f} MiB（{max(_w, key=_w.get)}）")
            A("  ⚠ 保留 - 配置 的差 ≈ 配置器快取＋碎片；這個跑次的台帳 VRAM 不可引用（每段 reset 了峰值統計）")
        A("")
        A("判讀：")
        A("  wall >> GPU 的段落 = **CPU 側阻塞**（dataloader、H2D 搬運、Python 開銷）")
        A("  wall ~= GPU 的段落 = 真的在算")
        A("  『觸發次數』遠小於步數的是**週期性事件**（trim 每 500 步、densify 每 150 步）")
        A("  ⚠⚠ 週期性事件的『wall ms/步』是按**取樣視窗**攤平的，**不是按真實週期** ——")
        A("     取樣視窗不是週期的整數倍時會低估。正確的攤平要自己算：")
        A("       該事件的每步成本 = 『每次 wall ms』 / 真實週期（trim = contribution_prune_interval）")
        A("       全跑次佔比       = 每次成本 x 觸發總次數 / 總跑次時間")
        A("     例：本工具量到 trim 一次 50.9 s、視窗 1,000 步只抓到 1 次 => 印出 50.91 ms/步，")
        A("        但週期是 500 步 => 真實是 **101.8 ms/步**（densify 期間），差 2 倍。")
        txt = "\n".join(lines)
        print("\n" + txt, flush=True)
        try:
            with open(out_path, "w") as f:
                f.write(txt + "\n")
        except Exception:
            pass


@torch.no_grad()
def normal_gain_step(means: torch.Tensor, means_before: torch.Tensor, rotations: torch.Tensor, gain: float) -> None:
    """★ 11-09 位置更新只在面元法向放大 gain 倍（就地改 means；切向照原樣）。

    位置 lr x2（11-07 預設）在 b3 換到幾何（F1 +0.014、地面、點精靈 26 -> 19%），但全場景 b1／b4 牆面紋理被抹掉
    （拆解：拿掉 lr x2 補回 −0.33 dB 的 87%）；拆因已知增益來自梯度步長、不是 MCMC 雜訊（`實驗分析/36`）。
    假說：幾何增益＝面元沿法向走到真實深度；紋理被抹＝帶紋理的面元在面內滑動 => 只放大法向那一半。
    必須改「更新量」而不是梯度：Adam 的 m/sqrt(v) 對梯度大小不敏感，lr 加倍＝更新量加倍。
    法向＝2DGS 面元旋轉矩陣第三欄（前兩欄是 scales 的兩軸）。"""
    if gain == 1.0 or means.shape[0] != means_before.shape[0]:
        return
    q = rotations / rotations.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r, x, y, z = q.unbind(-1)
    n = torch.stack([2 * (x * z + r * y), 2 * (y * z - r * x), 1 - 2 * (x * x + y * y)], -1).to(means.dtype)
    d = ((means - means_before) * n).sum(-1, keepdim=True)
    means.add_((gain - 1.0) * d * n)


class GaussianSplatting(LightningModule):
    def __init__(
            self,
            light_gaussian: LightGaussian,  # TODO: may be should implement as a hook
            save_iterations: List[int],
            gaussian: Gaussian = lazy_instance(VanillaGaussian),
            background_color: Tuple[float, float, float] = (0., 0., 0.),
            random_background: bool = False,
            output_path: str = None,
            correct_color: bool = False,
            test_speed: bool = False,
            save_val_output: bool = False,
            save_val_metrics: bool = None,
            max_save_val_output: int = -1,
            renderer: Union[Renderer, RendererConfig] = lazy_instance(VanillaRenderer),
            metric: Metric = lazy_instance(VanillaMetrics),
            density: DensityController = lazy_instance(VanillaDensityController),
            save_ply: bool = False,
            web_viewer: bool = False,
            initialize_from: str = None,
            overwrite_config: bool = True,
            initializer: Optional[Initializer] = None,
            renderer_output_types: Optional[List[str]] = None,
            train_strips: int = 1,
            dynamic_strips: bool = False,
            strip_vram_target_gb: float = 5.4,
            strip_v_os_gb: float = 0.8,
            strip_safety: float = 0.6,
            strip_max: int = 8,
            grad_checkpoint: bool = False,
            train_res_schedule: str = "",
            geo_res_scale: float = 1.0,
            post_growth_app_lr: float = 1.0,
            late_geo_interval: int = 0,
            late_geo_from: float = 0.75,
            outside_pool_start: int = 0,
            outside_pool_trainable: bool = True,
            outside_pool_freeze_step: int = 0,
            outside_pool_margin: float = 0.1,
            outside_pool_min_scale_q: float = 0.0,
            outside_pool_sweep_interval: int = 0,
            outside_pool_price: float = 0.0,
            outside_pool_keep: float = 1.0,
            train_log_interval: int = 1,
            cap_ctrl: bool = False,
            cap_ctrl_adjust: bool = True,
            cap_ctrl_holdout_frac: float = 0.015,
            cap_ctrl_from: int = 6000,
            cap_ctrl_interval: int = 1500,
            cap_ctrl_until: int = -1,
            cap_ctrl_step: float = 0.1,
            cap_ctrl_init: int = 0,
            cap_ctrl_min: int = 200000,
            cap_ctrl_hole_hi: float = 0.02,
            cap_ctrl_hole_lo: float = 0.005,
            cap_ctrl_gain_hi: float = 0.02,
            cap_ctrl_gain_lo: float = 0.005,
            # ★ 11-09 位置更新只在面元法向放大（1.0＝關；見 normal_gain_step）
            means_normal_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.automatic_optimization = False
        self.save_hyperparameters()

        # setup models
        self.gaussian_model = gaussian.instantiate()
        self.frozen_gaussians = None

        self.light_gaussian_hparams = light_gaussian

        # instantiate renderer
        if isinstance(renderer, RendererConfig):
            renderer = renderer.instantiate()
        self.renderer = renderer

        self.renderer_output_types = renderer_output_types

        # instantiate density controller
        self.density_controller = density.instantiate()

        # metrics
        self.metric = metric.instantiate()

        # initializer (optional, opt-in). None => fall back to legacy initialize_from path.
        self.gaussian_initializer = initializer.instantiate() if initializer is not None else None

        # background color
        self.background_color = torch.tensor(background_color, dtype=torch.float32)
        if random_background is True:
            self.get_background_color = self._random_background_color
        else:
            self.get_background_color = self._fixed_background_color

        self.web_viewer: TrainingViewer = None

        self.batch_size = 1
        self.restored_epoch = 0
        self.restored_global_step = 0
        self._floats_per_point = None  # cached for dynamic-K load estimate
        self._best_val_psnr = -1.0     # best-val tracking (surfaces if final != best)
        self._best_val_step = -1

        self.max_image_saving_threads = 16
        self.image_queue = queue.Queue(maxsize=self.max_image_saving_threads)
        self.image_saving_threads = []

        self.val_metrics: List[Tuple[str, Dict]] = []

        # hooks
        self.on_train_start_hooks: List[Callable[[GaussianModel, Self], None]] = []
        self.on_after_backward_hooks: List[Callable[[Dict, Any, GaussianModel, int, Self], None]] = []
        self.on_train_batch_end_hooks: List[Callable[[Dict, Any, GaussianModel, int, Self], None]] = []

    def log_metrics(
            self,
            metrics: dict,
            prog_bar: dict,
            prefix: str,
            on_step: bool,
            on_epoch: bool,
            name_prefix: str = "",
    ):
        for name in metrics:
            self.log(
                f"{prefix}/{name_prefix}{name}",
                metrics[name],
                # .get, not [name]: a metric without a prog_bar entry used to KeyError here, and
                # for a validate-only metric that surfaces at the FIRST val -- hours into a run.
                # Not showing it in the progress bar is the harmless default.
                prog_bar=prog_bar.get(name, False),
                on_step=on_step,
                on_epoch=on_epoch,
                batch_size=self.batch_size,
            )

    def _train_log_due(self, global_step: int) -> bool:
        """★ 2026-11-05 `train_log_interval`（使用者 11-05：log 做成開關，量總時間時再關）：
        1＝每步記錄 train/* 指標（原行為）；k > 1＝每 k 步一次；0＝訓練中不記錄 train/*（val／test 照常）；
        k < 0（11-13）＝只在 global_step＝|k| 與最後一步記（log0 臂用 −50：與每步記錄的底同一對起訖步，tfevents 首尾計時可比）。
        每步記錄要把指標交給 Lightning（lab 11-02 計時：log_metrics 0.81 ms／步）；train_status 的 loss 也跟著這個節奏更新。"""
        k = int(self.hparams.get("train_log_interval", 1) or 0)
        if k < 0:   # ★ 11-13 只記兩筆：global_step＝|k|（Lightning 預設每 50 步才寫 => 取 50 剛好落在第一個會寫的步）與最後一步 => 純訓練計時與每步記錄的底同起訖
            return global_step == -k or global_step == int(getattr(self.trainer, "max_steps", -1) or -1)
        return k == 1 or (k > 1 and global_step % k == 0)

    # ────────── 採樣控制顆數（cap_ctrl_*；2026-11-05 使用者）
    #   起訓時從本塊訓練相機挑「看到的東西別人也看得到」的 cap_ctrl_holdout_frac 台當驗證視角（internal/utils/cap_ctrl.py）；
    #   它們在 cap_ctrl_until（預設＝densify_until）之前不訓練（整步跳過，步數不前進），之後放回。
    #   cap_ctrl_from 起每 cap_ctrl_interval 步渲染驗證視角（只算塊內 A 像素）=> 誤差 L1、透空率 => cap 加／減 cap_ctrl_step（cap_ctrl.decide）。
    #   density cap_max＝硬體上限；cap_ctrl_init＝起始容量。cap_ctrl_adjust=false＝只留出與記錄、cap 不動（對照組）。
    def _cap_ctrl_until(self) -> int:
        u = int(self.hparams.get("cap_ctrl_until", -1) or -1)
        return u if u > 0 else int(self.density_controller.config.densify_until_iter)

    def _cap_ctrl_state(self):
        st = getattr(self, "_cc", None)
        if st is not None:
            return st
        from internal.utils.cap_ctrl import select_safe_holdout
        hp = self.hparams
        ts = self.trainer.datamodule.dataparser_outputs.train_set
        hold, info = select_safe_holdout(self.trainer.datamodule.hparams["path"], ts.image_names,
                                         frac=float(hp.get("cap_ctrl_holdout_frac", 0.015)))
        st = self._cc = {"hold": hold, "cache": {}, "hist": []}
        dc = self.density_controller
        ci = int(hp.get("cap_ctrl_init", 0) or 0)
        if ci > 0:
            dc._cap_cut = max(int(getattr(dc, "_cap_cut", 0) or 0), int(dc.config.cap_max) - ci)
        print(f"[cap-ctrl] ✅ 首次觸發：留出 {info['K']}／{info['n_cam']} 台當驗證視角（從最安全的 {info['pool']} 台抽；"
              f"它們看到的點裡觀測 <= 4 台的比例 {info['weak_pick']:.1%}，全部相機平均 {info['weak_all']:.1%}），"
              f"{self._cap_ctrl_until():,} 步前不訓練、之後放回；容量 {int(dc.config.cap_max) - int(getattr(dc, '_cap_cut', 0) or 0):,}"
              f"（硬體上限 {int(dc.config.cap_max):,}）；{'會調整' if hp.get('cap_ctrl_adjust', True) else '只記錄、不調整（對照組）'}", flush=True)
        return st

    def _cap_ctrl_skip(self, batch) -> bool:
        """留出的驗證視角：控制期內整步跳過（不做 optimizer step => global_step 不前進），順便把影像與相機留下來給檢查用。"""
        if self.trainer.global_step + 1 > self._cap_ctrl_until():
            return False
        st = self._cap_ctrl_state()
        name = os.path.basename(str(batch[1][0]))
        if name not in st["hold"]:
            return False
        if name not in st["cache"]:
            st["cache"][name] = (batch[0], batch[1][1].detach().to("cpu"))
        self._skip_this_batch = True
        return True

    @torch.no_grad()
    def _cap_ctrl_check(self, step: int) -> None:
        import math
        from internal.utils.cap_ctrl import decide
        hp = self.hparams
        st = self._cap_ctrl_state()
        if not st["cache"]:
            if not getattr(self, "_cc_warned", False):
                self._cc_warned = True
                print(f"⚠⚠ [cap-ctrl] step {step}：驗證視角一張都還沒輪到（快取空）=> 這次不判", flush=True)
            return
        bg = torch.zeros(3, device=self.gaussian_model.get_xyz.device)
        l1s, holes, mses = [], [], []
        _use_mask = hasattr(self.metric, "_block_mask_get") and bool(getattr(getattr(self.metric, "config", None), "block_mask_dir", ""))
        for name, (cam, gt) in st["cache"].items():
            out = self.renderer(cam, self.gaussian_model, bg_color=bg, render_types=self.renderer_output_types)
            r = out["render"].clamp(0, 1)
            g = gt.to(r.device)
            g = g.float() / 255.0 if not g.is_floating_point() else g.float()
            m = None
            if _use_mask:
                mm = self.metric._block_mask_get(name, tuple(g.shape[-2:]), r.device)
                m = (mm == 1) if mm is not None else None
            if m is None:
                m = torch.ones(g.shape[-2:], dtype=torch.bool, device=r.device)
            if not bool(m.any()):
                continue
            d = (r - g)
            l1s.append(float(d.abs().mean(0)[m].mean()))
            mses.append(float((d * d).mean(0)[m].mean()))
            a = out.get("rend_alpha")
            if a is not None:
                holes.append(float((a[0][m] < 0.5).float().mean()))
        if not l1s:
            return
        L1 = sum(l1s) / len(l1s)
        H = sum(holes) / len(holes) if holes else 0.0
        P = sum(-10 * math.log10(max(x, 1e-12)) for x in mses) / len(mses)
        dc = self.density_controller
        capmax = int(dc.config.cap_max)
        cap = capmax - int(getattr(dc, "_cap_cut", 0) or 0)
        N = int(self.gaussian_model.n_gaussians)
        prev = st["hist"][-1] if st["hist"] else None
        act, new, gain = decide(prev, L1, H, N, cap, capmax, int(hp.get("cap_ctrl_min", 200000)), float(hp.get("cap_ctrl_step", 0.1)),
                                float(hp.get("cap_ctrl_hole_hi", 0.02)), float(hp.get("cap_ctrl_hole_lo", 0.005)),
                                float(hp.get("cap_ctrl_gain_hi", 0.02)), float(hp.get("cap_ctrl_gain_lo", 0.005)))
        if not bool(hp.get("cap_ctrl_adjust", True)):
            act, new = f"（對照組，原本會：{act}）", cap
        elif new != cap:
            dc._cap_cut = capmax - new
        st["hist"].append({"step": step, "L1": L1, "hole": H, "psnr": P, "N": N, "cap": cap, "act": act})
        print(f"[cap-ctrl] step {step}：驗證 {len(l1s)} 台（塊內）L1 {L1:.4f}"
              + (f"（進步 {gain:+.2%}）" if gain is not None else "") + f"、PSNR {P:.2f}、透空 {H:.2%}｜N {N:,}／cap {cap:,}"
              + f" => {act}" + (f"，cap -> {new:,}" if new != cap else ""), flush=True)

    def _fixed_background_color(self):
        return self.background_color

    def _random_background_color(self):
        return torch.rand(3)

    def _initialize_from_trained_model(self, load_path: str = None, overwrite_config: bool = None):
        # assert self.hparams["gaussian"].extra_feature_dims == 0
        # load_path/overwrite_config default to hparams for backward compatibility
        # (legacy initialize_from path). CheckpointInitializer passes them explicitly.
        if load_path is None:
            load_path = self.hparams["initialize_from"]
        if overwrite_config is None:
            overwrite_config = self.hparams["overwrite_config"]

        from internal.utils.gaussian_model_loader import GaussianModelLoader
        load_from = GaussianModelLoader.search_load_file(load_path)

        if load_from.endswith(".ply") is True:
            # Load tensor parameters from PLY into the already-configured model.
            # Reuse self.gaussian_model so the full optimization config (LR, scheduler,
            # optimizer class) set by jsonargparse is preserved.
            from internal.utils.gaussian_utils import GaussianPlyUtils
            ply_data = GaussianPlyUtils.load_from_ply(load_from).to_parameter_structure()
            n = ply_data.xyz.shape[0]
            gaussian_model = self.gaussian_model
            gaussian_model.setup_from_number(n)
            gaussian_model.to(self.device)
            state_dict = {
                "gaussians.means": ply_data.xyz.to(self.device),
                "gaussians.opacities": ply_data.opacities.to(self.device),
                "gaussians.shs_dc": ply_data.features_dc.to(self.device),
                # shs_rest not loaded: PLY has sh_degree=0, leave zeros and let training learn.
                "gaussians.scales": ply_data.scales.to(self.device),
                "gaussians.rotations": ply_data.rotations.to(self.device),
            }
            gaussian_model.load_state_dict(state_dict, strict=False)
            renderer = self.renderer
        else:
            # load from ckpt
            gaussian_model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(
                load_from,
                device=self.device,
                eval_mode=False,
                pre_activate=False,
            )

        # Expand shs_rest when configured sh_degree > checkpoint's sh_degree
        # (e.g., coarse trained at sh_degree=0, fine-tuning at sh_degree=2)
        cfg_sh = self.gaussian_model.config.sh_degree
        ckpt_sh = gaussian_model.config.sh_degree
        if cfg_sh > ckpt_sh:
            cfg_rest_dim = (cfg_sh + 1) ** 2 - 1
            shs_rest_param = gaussian_model.gaussians["shs_rest"]
            padded = torch.zeros(
                shs_rest_param.shape[0], cfg_rest_dim, 3,
                device=shs_rest_param.device, dtype=shs_rest_param.dtype,
            )
            if shs_rest_param.shape[1] > 0:
                padded[:, :shs_rest_param.shape[1]] = shs_rest_param.data
            gaussian_model.gaussians["shs_rest"] = torch.nn.Parameter(padded)
            gaussian_model.config.sh_degree = cfg_sh
            print(f"SH degree expanded: {ckpt_sh} -> {cfg_sh} "
                  f"(shs_rest: {list(shs_rest_param.shape)} -> {list(padded.shape)})")

        # replace config
        if overwrite_config:
            self.hparams["gaussian"] = gaussian_model.config
            self.gaussian_model = gaussian_model
        else:
            org_config = self.gaussian_model.config
            self.gaussian_model = gaussian_model
            self.gaussian_model.config = org_config

        # call for renderer
        # ⚠⚠ 2026-09-14：從 .ckpt 初始化時，上面拿到的是 **ckpt 裡存的 renderer**，會把 config/CLI 的
        #   renderer 整個換掉（官方原始碼同一行也是這樣）。官方 aerial 的 trim 階段吃的 coarse 設了
        #   `diable_trimming: true` => **trim 階段其實一次都沒 trim**（本機 official_ft_blk5 60k 步
        #   `Trimming` 出現 0 次）；`--model.renderer.init_args.*` 也全部無效，而 config.yaml 仍記下要求值。
        #   `CITYGS_KEEP_CFG_RENDERER=1` => overwrite_config=False 時保留 config 的 renderer（只取權重）；
        #   預設不設 => 行為與先前逐位元相同。
        _keep = overwrite_config is False and load_from.endswith(".ply") is False \
            and os.environ.get("CITYGS_KEEP_CFG_RENDERER", "") == "1"
        _cfg_r = self.renderer
        # ⚠⚠ 2026-09-18：ckpt 裡的 renderer 是**當時那份程式碼**反序列化出來的實例 =>
        #   之後新增的旗標它**沒有**，而 renderer 是 nn.Module，直接 `self.新旗標` 會走到
        #   `nn.Module.__getattr__` 丟 AttributeError ⇒ **跑到第一次週期 trim 才當場死**
        #   （實測：lab/stepcost2_lab_hi 吃 09-13 的 cs_base ckpt，step 1,000 死在
        #    `'SepDepthTrim2DGSRenderer' object has no attribute 'trim_by_value_per_cost'`，
        #    而它已經跑完 800 步、報告都寫出來了 => 是「舊 ckpt ＋ 新程式碼」的相容性問題）
        #   ⇒ 用 config 建好的那個 renderer 回填缺少的屬性（只補不覆蓋），並印出補了什麼。
        if renderer is not _cfg_r and isinstance(renderer, type(_cfg_r)):
            _bf = []
            for _k, _v in vars(_cfg_r).items():
                if _k.startswith("_") or _k in vars(renderer):
                    continue
                setattr(renderer, _k, _v)
                _bf.append(f"{_k}={_v!r}")
            if _bf:
                print(f"[init-renderer] ⚠ ckpt 的 renderer 缺 {len(_bf)} 個較新的屬性，已用 config 預設回填："
                      f"{', '.join(_bf[:8])}{' …' if len(_bf) > 8 else ''}", flush=True)
        def _rflags(r):
            return (f"{type(r).__name__} diable_trimming={getattr(r, 'diable_trimming', '-')} "
                    f"trim_by_value_per_cost={getattr(r, 'trim_by_value_per_cost', '-')}")
        if _keep:
            print(f"[init-renderer] ✅ 保留 config 的 renderer：{_rflags(_cfg_r)}（ckpt 裡的是 {_rflags(renderer)}）", flush=True)
        else:
            if renderer is not _cfg_r and _rflags(renderer) != _rflags(_cfg_r):
                print(f"[init-renderer] ⚠⚠ **renderer 被 ckpt 覆蓋**：config 要求 {_rflags(_cfg_r)} => 實際 {_rflags(renderer)}"
                      f"（要保留 config 的就設 CITYGS_KEEP_CFG_RENDERER=1）", flush=True)
            self.renderer = renderer

        print(f"initialize from {load_from}: sh_degree={self.gaussian_model.max_sh_degree}, overwrite_config={overwrite_config}")

    def setup(self, stage: str):
        from internal.utils.stage_timer import mark, record
        mark("模型 setup 開始")
        if stage == "fit":
            record("output_path", self.hparams["output_path"])
            record("run", os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(self.hparams["output_path"])))) if "/blocks/" in self.hparams["output_path"] else os.path.basename(os.path.abspath(self.hparams["output_path"])))

        self.renderer.setup(stage=stage, lightning_module=self)

        if stage == "fit":
            if self.gaussian_initializer is not None:
                # new opt-in module path
                self.gaussian_initializer.initialize(self, stage)
            elif self.hparams["initialize_from"] is None:
                # legacy path: SfM point-cloud cold start
                self.gaussian_model.setup_from_pcd(xyz=self.trainer.datamodule.point_cloud.xyz, rgb=self.trainer.datamodule.point_cloud.rgb / 255.)
            else:
                # legacy path: load from ckpt / ply
                self._initialize_from_trained_model()
        else:
            if self.hparams["save_val_metrics"] is None:
                self.hparams["save_val_metrics"] = True

        mark("模型初始化完成（init 點雲／ckpt、renderer）")
        self.metric.setup(stage=stage, pl_module=self)
        mark("metric setup 完成（深度支撐、SfM 豁免等）")
        self.density_controller.setup(stage=stage, pl_module=self)
        mark("density setup 完成")

        # use different image log method based on the logger type
        self.log_image = None
        if isinstance(self.logger, lightning.pytorch.loggers.TensorBoardLogger):
            self.log_image = self.tensorboard_log_image
        elif isinstance(self.logger, lightning.pytorch.loggers.WandbLogger):
            self.log_image = self.wandb_log_image

    def on_load_checkpoint(self, checkpoint) -> None:
        # reinitialize parameters based on the gaussian number in the checkpoint
        self.gaussian_model.setup_from_number(checkpoint["state_dict"]["gaussian_model.gaussians.means"].shape[0])
        if "frozen_gaussians.means" in checkpoint["state_dict"]:
            from internal.utils.gaussian_containers import TensorDict
            self.frozen_gaussians = TensorDict({
                k: torch.empty_like(checkpoint["state_dict"]["frozen_gaussians.{}".format(k)])
                for k in self.gaussian_model.property_names
            })

        # get epoch and global_step, which used in the output path of the validation and test images
        self.restored_epoch = checkpoint["epoch"]
        self.restored_global_step = checkpoint["global_step"]

        if "outside_pool" in checkpoint:
            from internal.utils.outside_pool import OutsidePool
            self.gaussian_model._outside_pool = OutsidePool.from_state(checkpoint["outside_pool"])

        # call for renderer
        self.renderer.on_load_checkpoint(self, checkpoint)
        # call density controller's hook
        self.density_controller.on_load_checkpoint(self, checkpoint)

        super().on_load_checkpoint(checkpoint)

    def on_save_checkpoint(self, checkpoint) -> None:
        from internal.utils.stage_timer import mark
        mark("存 ckpt（step {}）".format(self.trainer.global_step))
        # ★ 2026-11-21 晚 紀錄/實驗分析/40 §1.6：訓練中高階 SH 存成 K 維基底係數 => ckpt 還原成 15 維（合併、評估、viewer 照舊能讀）。
        #   ⚠ optimizer_states 裡 shs_rest 的 Adam 仍是 K 維 => 這種 ckpt 不能直接接續訓練。
        _U = getattr(self.gaussian_model, "_sh_U", None)
        if _U is not None:
            _k = "gaussian_model.gaussians.shs_rest"
            _sd = checkpoint.get("state_dict", {})
            _meta = getattr(self.gaussian_model, "_sh_basis_meta", {}) or {}
            if _meta.get("global", False):
                # ★ 11-22 40 §1.7：全場景共用基底 => 直接存低維（shs_rest [N,K,3]、Adam 也是 K 維）＋基底；讀檔（GaussianModelLoader）時展開成 15 維
                checkpoint["sh_basis"] = {"U": _U.detach().float().cpu(), "k": int(_meta.get("k", _U.shape[1] + 1)), "file": _meta.get("file", "")}
            elif _k in _sd and _sd[_k].dim() == 3 and _sd[_k].shape[1] == _U.shape[1]:
                _sd[_k] = torch.einsum("lj,njc->nlc", _U.to(_sd[_k].device, _sd[_k].dtype), _sd[_k]).contiguous()
        # store some extra parameters
        # checkpoint["gaussian_model_extra_state_dict"] = {
        #     "max_radii2D": self.gaussian_model.max_radii2D,
        #     "xyz_gradient_accum": self.gaussian_model.xyz_gradient_accum,
        #     "denom": self.gaussian_model.denom,
        #     "spatial_lr_scale": self.gaussian_model.spatial_lr_scale,
        #     "active_sh_degree": self.gaussian_model.active_sh_degree,
        # }
        _pool = getattr(self.gaussian_model, "_outside_pool", None)
        if _pool is not None:
            checkpoint["outside_pool"] = _pool.state()      # 不進 state_dict：merge／舊工具照舊只讀可訓練集合
        super().on_save_checkpoint(checkpoint)

    def tensorboard_log_image(self, tag: str, image_tensor):
        self.logger.experiment.add_image(
            tag,
            image_tensor,
            self.trainer.global_step,
        )

    def wandb_log_image(self, tag: str, image_tensor):
        image_dict = {
            tag: wandb.Image(image_tensor),
        }
        self.logger.experiment.log(
            image_dict,
            step=self.trainer.global_step,
        )

    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        if batch[0].device != self.device:
            return super().transfer_batch_to_device(batch, device, dataloader_idx)

        camera, image_info, extra_data = batch
        image_name, gt_image, masked_pixels = image_info

        if extra_data is not None:
            extra_data = super().transfer_batch_to_device(extra_data, device, dataloader_idx)
        if gt_image is not None:
            gt_image = gt_image.to(device)
        if masked_pixels is not None:
            masked_pixels = masked_pixels.to(device)

        return camera, (image_name, gt_image, masked_pixels), extra_data

    def forward(self, camera):
        if self.training is True:
            if self.hparams.get("grad_checkpoint", False):
                # Gradient checkpointing (orthogonal VRAM lever to K-strips): don't
                # retain the render's forward activations (the ∝N backward buffers +
                # SB color graph, measured 2.4G@1.45M); recompute them during backward.
                # Trades ~1 extra forward for lower peak. Render is deterministic given
                # params+camera (MCMC noise is added elsewhere) so recompute is exact.
                import torch.utils.checkpoint as _ckpt

                # ★ 2026-10-17 塊外遮罩（metric.block_mask_dir）要知道本步的背景色 => 記在 self._last_bg（只多存一個 3 維向量）
                self._last_bg = self.get_background_color().to(camera.R.device)

                def _render():
                    return self.renderer.training_forward(
                        self.trainer.global_step, self, camera, self.gaussian_model,
                        bg_color=self._last_bg,
                        render_types=self.renderer_output_types,
                    )
                return _ckpt.checkpoint(_render, use_reentrant=False)
            self._last_bg = self.get_background_color().to(camera.R.device)
            return self.renderer.training_forward(
                self.trainer.global_step,
                self,
                camera,
                self.gaussian_model,
                bg_color=self._last_bg,
                render_types=self.renderer_output_types,
            )
        return self.renderer(
            camera,
            self.gaussian_model,
            bg_color=self._fixed_background_color().to(camera.R.device),
            render_types=self.renderer_output_types,
        )

    def optimizers(self, use_pl_optimizer: bool = True):
        optimizers = super().optimizers(use_pl_optimizer=use_pl_optimizer)

        if isinstance(optimizers, list) is False:
            return [optimizers]

        """
        IMPORTANCE: the global_step will be increased on every step() call of all the optimizers,
        issue https://github.com/Lightning-AI/lightning/issues/17958,
        here change _on_before_step and _on_after_step to override this behavior.
        """
        for idx, optimizer in enumerate(optimizers):
            if idx == 0:
                continue
            optimizer._on_before_step = lambda: self.trainer.profiler.start("optimizer_step")
            optimizer._on_after_step = lambda: self.trainer.profiler.stop("optimizer_step")

        return optimizers

    def lr_schedulers(self) -> Union[None, List[LRSchedulerPLType], LRSchedulerPLType]:
        schedulers = super().lr_schedulers()

        if schedulers is None:
            return []

        if isinstance(schedulers, list) is False:
            return [schedulers]

        return schedulers

    def is_final_step(self, step: int = None):
        if step is None:
            step = self.trainer.global_step
        if self.trainer.max_steps > 0 and step >= self.trainer.max_steps:
            return True
        # TODO: make it works when max_epochs set
        return False

    def on_train_start(self) -> None:
        super().on_train_start()
        from internal.utils.stage_timer import mark
        mark("on_train_start")

        # kernel/color-representation banner: which rasterizer + color rep + floats/point
        if self.trainer.global_rank == 0:
            try:
                floats_per_point = sum(
                    int(torch.tensor(p.shape[1:]).prod()) if p.dim() > 1 else 1
                    for p in self.gaussian_model.properties.values()
                )
                color_rep = "SH{}".format(self.gaussian_model.max_sh_degree)
                if hasattr(self.gaussian_model, "get_sb_params"):
                    color_rep += "+SB{}".format(self.gaussian_model.config.sb_number)
                print("[kernel] renderer={} model={} color={} floats/point={}".format(
                    self.renderer.__class__.__name__,
                    self.gaussian_model.__class__.__name__,
                    color_rep,
                    floats_per_point,
                ))
            except Exception as e:  # banner must never break training
                print("[kernel] banner unavailable: {}".format(e))

        if self.hparams["web_viewer"] is True and self.trainer.global_rank == 0:
            if self.trainer.datamodule.hparams["parser"].__class__.__name__.lower() in ["blender", "nsvf", "matrixcity"]:
                up = torch.tensor([0., 0., 1.])
            else:
                c2w = self.trainer.datamodule.dataparser_outputs.train_set.cameras.world_to_camera[:, :3, :3]
                up = c2w[:, :3, 1].mean(dim=0)
                up = -up / torch.linalg.norm(up)
            self.web_viewer = TrainingViewer(
                camera_names=self.trainer.datamodule.dataparser_outputs.train_set.image_names,
                cameras=self.trainer.datamodule.dataparser_outputs.train_set.cameras,
                up_direction=up.cpu().numpy(),
                camera_center=self.trainer.datamodule.dataparser_outputs.train_set.cameras.camera_center.mean(dim=0).cpu().numpy(),
                available_appearance_options=self.trainer.datamodule.dataparser_outputs.appearance_group_ids,
            )
            self.web_viewer.start()

        for i in self.on_train_start_hooks:
            i(self.gaussian_model, self)

    def on_train_batch_start(self, batch: Any, batch_idx: int):
        if self.trainer.global_step == 0 and not getattr(self, "_stage_first", False):
            self._stage_first = True
            from internal.utils.stage_timer import mark
            mark("第一步開始（拿到第一個 batch）")
        if self.web_viewer is not None:
            self.web_viewer.training_step(
                self.gaussian_model,
                self.renderer,
                self._fixed_background_color(),
                self.trainer.global_step,
            )
        return super().on_train_batch_start(batch, batch_idx)

    def _train_res_scale(self, step: int) -> float:
        """`train_res_schedule`＝"到第幾步:倍率,..."（例 "15000:0.5,30000:0.75" => <15k 用 0.5、<30k 用 0.75、之後 1.0）。空字串＝關。"""
        sch = getattr(self, "_res_sch", None)
        if sch is None:
            txt = str(self.hparams.get("train_res_schedule", "") or "").strip()
            sch = sorted((int(a), float(b)) for a, b in (x.split(":") for x in txt.split(",") if x.strip()))
            self._res_sch = sch
        for until, sc in sch:
            if step < until:
                return sc
        return 1.0

    def _outside_pool_step(self, step: int):
        """塊外池（internal/utils/outside_pool.py）：
        step == outside_pool_start         把盒＋margin 之外的可訓練顆粒搬進池（trainable=A；否則立刻凍結＝B）
        每 outside_pool_sweep_interval 步   之後跑到盒外的可訓練顆粒也搬進去（MCMC 搬移／加點可能把顆粒放到外面）
        step == outside_pool_freeze_step    池凍結（A+B：低解析度期可訓練、解析度提高後凍結）"""
        from internal.utils.outside_pool import OutsidePool, block_outside_mask
        hp = self.hparams
        start, freeze = int(hp["outside_pool_start"]), int(hp.get("outside_pool_freeze_step", 0) or 0)
        iv = int(hp.get("outside_pool_sweep_interval", 0) or 0)
        pool = getattr(self.gaussian_model, "_outside_pool", None)
        sweep = pool is not None and iv > 0 and step > start and (step - start) % iv == 0
        if step == start or sweep:
            pc = self.trainer.datamodule.hparams["parser"]
            if getattr(pc, "block_id", None) is None:
                raise RuntimeError("outside_pool 需要分塊訓練（parser.block_id）")
            out = block_outside_mask(self.gaussian_model.get_xyz, pc, float(hp.get("outside_pool_margin", 0.1)))
            n_mv = int(out.sum())
            if n_mv > 0:
                props = self.gaussian_model.properties
                raw = {k: props[k][out].detach() for k in ("means", "opacities", "scales", "rotations", "shs_dc")}
                self.density_controller._prune_points(out, self.gaussian_model, self.gaussian_optimizers)
                # 去重（10-11 使用者）：池在第 2 步建立，成員幾乎全是 dup init 的 K 份副本 => 建池時只留 1/K（固定種子隨機），其餘刪掉
                keep = float(hp.get("outside_pool_keep", 1.0) or 1.0)
                if pool is None and keep < 1.0:
                    g = torch.Generator(device="cpu").manual_seed(0)
                    sel = torch.randperm(n_mv, generator=g)[:max(1, int(round(n_mv * keep)))].to(raw["means"].device)
                    raw = {k: v[sel] for k, v in raw.items()}
                    print(f"[outside-pool] ✅ 去重：搬出 {n_mv:,} 顆只留 {raw['means'].shape[0]:,}（keep {keep:.3f}），其餘刪除", flush=True)
                if pool is None:
                    q = float(hp.get("outside_pool_min_scale_q", 0.0) or 0.0)
                    ms = float(torch.quantile(torch.exp(raw["scales"]).max(-1).values.float()[:1_000_000], q)) if q > 0 else None
                    pool = OutsidePool(raw, trainable=bool(hp.get("outside_pool_trainable", True)) and not (freeze and step >= freeze),
                                       min_scale=ms)
                    if not pool.trainable:
                        pool.freeze()
                    self.gaussian_model._outside_pool = pool
                    print(f"[outside-pool] ✅ step {step}: 盒＋{hp.get('outside_pool_margin', 0.1)} 之外 {n_mv:,} 顆搬進塊外池"
                          f"（{'可訓練 SH0' if pool.trainable else '凍結 SH0'}、{pool.bytes_per_point()} B／顆、尺寸下限 {ms}），"
                          f"可訓練集合剩 {self.gaussian_model.n_gaussians:,}（MCMC cap 只算這批）", flush=True)
                else:
                    pool.add(raw)
                    if not getattr(self, "_pool_sweep_announced", False):
                        self._pool_sweep_announced = True
                        print(f"[outside-pool] ✅ 首次清掃 step {step}：再搬 {n_mv:,} 顆，池 {pool.n:,}", flush=True)
            elif step == start:
                print(f"⚠⚠ [outside-pool] step {step}：盒外沒有任何顆粒 => 池沒建立（margin 太大？）", flush=True)
        # 池按成本計價（10-11 使用者：A 的峰值 5.22 vs best0 3.95 GB => 要同 VRAM 的版本）：MCMC cap ＝ 原 cap − price × 池顆數。
        #   price＝池內一顆對塊內一顆的 VRAM 比：常駐（A 208／B 52 vs 864 B）＋渲染暫存（約 780 B，只要被渲染都要付）=> A ≈ 0.60、B ≈ 0.51。
        #   0＝池免費（原本的 A／B／AB）。超過新 cap 時 MCMC 只是不再加點（add_new_gs 取 max(0, …)），不會強制刪除。
        price = float(hp.get("outside_pool_price", 0.0) or 0.0)
        if price > 0 and pool is not None:
            cfg = self.density_controller.config
            if getattr(self, "_pool_base_cap", None) is None:
                self._pool_base_cap = int(cfg.cap_max)
            new_cap = max(1, int(self._pool_base_cap - price * pool.n))
            if new_cap != cfg.cap_max:
                if not getattr(self, "_pool_price_announced", False):
                    self._pool_price_announced = True
                    print(f"[outside-pool] ✅ 池計價 {price}：cap {self._pool_base_cap:,} -> {new_cap:,}（池 {pool.n:,} 顆 x {price}）"
                          f"，可訓練集合現在 {self.gaussian_model.n_gaussians:,}", flush=True)
                cfg.cap_max = new_cap
        if pool is not None and freeze > 0 and step == freeze and pool.act is None:
            pool.freeze()
            print(f"[outside-pool] ✅ step {step}: 池凍結（{pool.n:,} 顆、{pool.bytes_per_point()} B／顆）", flush=True)

    def _downscale_batch(self, camera, batch, s: float, step: int):
        """訓練相機與 GT 同比例縮小：內參（fx、fy、cx、cy、寬高）按實際取整後的比例縮放；fov 與投影矩陣不變。
        GT 用 area 內插（等於平均池化，不混疊）。驗證／測試與 trim 的 record 不經過這裡 => 一律全解析度。"""
        import dataclasses
        import torch.nn.functional as F
        W, H = int(camera.width), int(camera.height)
        w, h = max(16, int(round(W * s))), max(16, int(round(H * s)))
        sx, sy = w / W, h / H
        cam = dataclasses.replace(
            camera,
            width=torch.tensor(w, dtype=camera.width.dtype, device=camera.width.device),
            height=torch.tensor(h, dtype=camera.height.dtype, device=camera.height.device),
            fx=camera.fx * sx, fy=camera.fy * sy, cx=camera.cx * sx, cy=camera.cy * sy)
        cam0, (name, gt, mask), extra = batch
        if gt is not None:
            gt = F.interpolate(gt[None].float(), size=(h, w), mode="area")[0].to(gt.dtype)
        if mask is not None:
            mask = F.interpolate(mask[None].float(), size=(h, w), mode="nearest")[0].to(mask.dtype)

        # ★ 11-06：額外資料（單目逆深度）與影像同大小時跟著縮小。大小不同時原樣保留：現有的使用端都按比例取樣
        #   （深度支撐閘門 geom_gate.update 用 深度圖寬／相機寬 換算座標；補洞 _hole_fill 先 interpolate 到渲染大小），
        #   所以低解析度步也對得上。新加的使用端若直接用相機像素座標索引深度圖，要自己處理。
        # ★ 11-13 規格 5 §3 lowres 檢查：額外資料是逆深度（校正深度把不可靠像素設 0＝無效），area 會把無效的 0 與跨深度邊界的值平均掉
        #   => 深度上限圖在邊界拿到假的中間深度。改 nearest：每個低解析度像素取一個原像素的值，有效／無效與深度都不混（只影響 lowres 臂）
        def _rs_t(t):
            if torch.is_tensor(t) and t.dim() >= 2 and tuple(t.shape[-2:]) == (H, W):
                lead = t.shape[:-2]
                y = F.interpolate(t.reshape(1, -1, H, W).float(), size=(h, w), mode="nearest")
                return y.reshape(*lead, h, w).to(t.dtype)
            return t
        if isinstance(extra, (tuple, list)):
            extra = type(extra)(_rs_t(t) for t in extra)
        elif extra is not None:
            extra = _rs_t(extra)
        last = getattr(self, "_res_last", None)
        if last != (w, h) and not getattr(self, "_res_geo_step", False):   # ★ 11-17 幾何步降解析度每 8 步來回，不印
            self._res_last = (w, h)
            print(f"[train-res] ✅ step {step}: 訓練解析度 {W}x{H} -> {w}x{h}（x{s:g}）"
                  + (f"；額外資料 {', '.join(str(tuple(t.shape)) for t in (extra if isinstance(extra, (tuple, list)) else [extra]) if torch.is_tensor(t))}"
                     "（與影像同大小的已縮小，其餘由使用端按比例取樣）" if extra is not None else ""), flush=True)
        return cam, (cam, (name, gt, mask), extra)

    def _late_phase_hooks(self, step):
        """★ 2026-12-06 使用者貼 Gemini「救短排程 F1」（F1 掉在 precision＝面元沒貼準表面）：
        post_growth_app_lr＝增生結束（densify_until_iter）後，SH 底色／高階 SH／不透明度三組的 lr 乘這個值（只乘一次；
          在 param_group 記 _app_scaled，接續訓練不會重複乘；SH 在 backward 內的 Adam 每步讀 group['lr']，一樣生效）。1.0＝關。
        late_geo_interval＝從總步數的 late_geo_from 起，法向與 dist 改成每 k 步一次（metric 原本就是「每 k 步、權重乘 k」=> 平均強度不變、次數變多；
          renderer／幾何步降解析度都讀同一個 metric config，一起切換）。0＝關。"""
        hp = self.hparams
        s = float(hp.get("post_growth_app_lr", 1.0) or 1.0)
        if s != 1.0 and not getattr(self, "_pg_app_done", False):
            du = int(getattr(self.density_controller.config, "densify_until_iter", 0) or 0)
            if step > du:
                n = 0
                for opt in (self.optimizers() if isinstance(self.optimizers(), (list, tuple)) else [self.optimizers()]):
                    for g in opt.param_groups:
                        if g.get("name") in ("shs_dc", "shs_rest", "opacities") and not g.get("_app_scaled", False):
                            g["lr"] = g["lr"] * s; g["_app_scaled"] = True; n += 1
                self._pg_app_done = True
                print(f"[post-growth-lr] ✅ 首次觸發 step {step}（增生到 {du}）：SH 底色／高階 SH／不透明度 lr x{s}（{n} 組）", flush=True)
                if n == 0:
                    print("[post-growth-lr] ⚠⚠ 一組都沒找到（param_group 名稱不符？）", flush=True)
        k = int(hp.get("late_geo_interval", 0) or 0)
        if k > 0 and not getattr(self, "_late_geo_done", False):
            ms = int(self.trainer.max_steps or 0)
            if ms > 0 and step >= int(float(hp.get("late_geo_from", 0.75)) * ms):
                mc = self.metric.config
                old = (getattr(mc, "lambda_normal_interval", 1), getattr(mc, "lambda_dist_interval", 1))
                mc.lambda_normal_interval = k
                mc.lambda_dist_interval = k
                self._late_geo_done = True
                print(f"[late-geo] ✅ 首次觸發 step {step}／{ms}：法向／dist 間隔 {old} -> {k}（權重乘 k 的規則不變）", flush=True)

    def training_step(self, batch, batch_idx):
        # ★ 2026-09-18 驗證用（預設關）：CITYGS_BATCH_HASH_STEPS=N => 前 N 步印出送進訓練的 GT 影像雜湊
        #   用來證明資料管線改動（uint8 快取等）對訓練輸入逐位元不變 —— 不受 GPU 運算非確定性影響
        _hn = int(os.environ.get("CITYGS_BATCH_HASH_STEPS", "0") or 0)
        if _hn > 0 and self.trainer.global_step < _hn:
            import hashlib as _hl
            try:
                _cam, (_nm, _gt, _mk), _ex = batch
                _h = _hl.sha1(_gt.detach().to("cpu").contiguous().numpy().tobytes()).hexdigest()[:16]
                print(f"[batch-hash] step {self.trainer.global_step} {_nm} {tuple(_gt.shape)} {str(_gt.dtype).replace('torch.','')} {_h}", flush=True)
            except Exception as _e:
                print(f"⚠⚠ [batch-hash] 取不到影像：{type(_e).__name__} {_e}", flush=True)
        # ★ 2026-11-05 採樣控制顆數：留出的驗證視角在控制期內整步跳過（on_train_batch_end 也跳過）
        if self.hparams.get("cap_ctrl", False) and self._cap_ctrl_skip(batch):
            return None
        camera, image_info, _ = batch
        # image_name, gt_image, masked_pixels = image_info
        # ★ 2026-11-29 不偏重要性抽樣（data.view_importance；internal/utils/view_importance.py）：這一步的 loss 權重 w＝1/(N p)
        from internal.utils import view_importance as _vimp
        _vis = _vimp.CURRENT
        self._is_w = _vis.weight(image_info[0]) if _vis is not None else None
        self.renderer._is_w = self._is_w

        global_step = self.trainer.global_step + 1  # must start from 1 to prevent densify at the beginning
        self._late_phase_hooks(global_step)   # ★ 12-06 增生結束後外觀 lr 降、後段幾何正則加密（要在下面讀間隔之前）
        # ★ 2026-10-09 低解析度起步（使用者：DLSS 式，前期顆數多時壓低逐像素／逐配對負載）
        _rs = self._train_res_scale(global_step)
        self._res_now = _rs                      # ★ 11-06 metric／renderer 讀它決定低解析度步的 dist 權重（metric.lambda_dist_lowres）
        # ★ 11-17 幾何步降解析度（geo_res_scale < 1；使用者「再壓低 2 倍」的候選④）：每 lambda_normal_interval 步的完整路徑步
        #   （法向＋深度上限＋閘門＋dist，一步是一般步的 2～2.4 倍、佔總時間 21～24%，紀錄/實驗分析/38 §1）改用 min(排程, geo_res_scale)。
        #   判斷與 renderer.training_forward 的 _geo 同一條規則（法向有作用的步；深度上限設成同一個間隔，落在同一步）。
        #   _res_now 只反映排程 => 這些步的 dist 照算、權重不變（lambda_dist_lowres 只管排程的低解析度期）。
        _gs = float(self.hparams.get("geo_res_scale", 1.0) or 1.0)
        if _gs < 1.0:
            _mc = getattr(self.metric, "config", None)
            _ln = float(getattr(_mc, "lambda_normal", 0.0) or 0.0)
            _nfr = int(getattr(_mc, "normal_regularization_from_iter", 0) or 0)
            _ni = int(getattr(_mc, "lambda_normal_interval", 1) or 1)
            self._res_geo_step = _ln > 0 and global_step > _nfr and (_ni <= 1 or global_step % _ni == 0) and _gs < _rs
            if self._res_geo_step:
                _rs = _gs
                if not getattr(self, "_geo_res_announced", False):
                    self._geo_res_announced = True
                    print(f"[geo-res] ✅ 首次觸發 step {global_step}：幾何步（每 {_ni} 步）用 {_gs} 倍解析度；排程倍率 {self._res_now}", flush=True)
        if _rs < 1.0:
            camera, batch = self._downscale_batch(camera, batch, _rs, global_step)
        if int(self.hparams.get("outside_pool_start", 0) or 0) > 0:
            self._outside_pool_step(global_step)

        # get optimizers and schedulers
        optimizers = self.optimizers()
        schedulers = self.lr_schedulers()

        # zero grad
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

        # save checkpoint
        # checkpoint will always be saved after final step, so do not save for final step here
        if global_step in self.hparams["save_iterations"] and self.is_final_step(global_step) is False and self.trainer.global_step != self.restored_global_step:
            self.save_gaussians()

        # call renderer hook
        _prof = getattr(self, "_step_prof", None)
        if _prof is None:
            _prof = self._step_prof = _StepProfiler()
        _prof.start_step()
        self.renderer.before_training_step(global_step, self)
        # ⚠ 這裡**只有起始 trim**（`if step != 1: return`）。週期性的 trim pass 在
        #   `after_training_step`（每 `contribution_prune_interval` 步、僅 densify 期），
        #   它不在 training_step 裡 => 另外標記，見 on_train_batch_end。
        _prof.mark("1 起始 trim（僅 step 1，一次性）")

        n_strips = self._decide_num_strips(camera, global_step)
        _prof.mark("2 decide_num_strips")
        if n_strips > 1:
            # K-strip tiled step: per-strip forward + backward bounds the rasterizer
            # buffers to ~1/K (budget-formula supply lever on the main-line kernel).
            outputs, metrics, prog_bar = self._strip_forward_backward(camera, batch, global_step, n_strips)
            _prof.mark("3-6 條帶 forward+loss+backward")
            if self._train_log_due(global_step):
                self.log_metrics(metrics, prog_bar, prefix="train", on_step=True, on_epoch=False)
            self._finish_training_step(optimizers, schedulers, outputs, batch, global_step)
            _prof.end_step("strip")
            return

        # ★ 2026-11-05 renderer.skip_unscored_pixels：渲染前先取本影像的 C 區（metric 的同一張遮罩），lean 訓練 forward 略過
        self._pix_skip = None
        # ★ 2026-11-27 renderer.vc_value_mask 也要這張遮罩（拿來當 V 的計分遮罩、不略過渲染）
        if (getattr(self.renderer, "skip_unscored_pixels", False) or getattr(self.renderer, "vc_value_mask", False)) \
                and hasattr(self.metric, "block_mask_skip"):
            _gt = batch[1][1]
            if (getattr(self.renderer, "vc_value_a_only", False) and getattr(self.renderer, "vc_value_mask", False)
                    and not getattr(self.renderer, "skip_unscored_pixels", False) and hasattr(self.metric, "block_mask_non_a")):
                # ★ 2026-11-28 價值只算 A 區：這張遮罩只當價值遮罩（vc_value_mask 不略過渲染），B＋C 的 T·α 都不算
                self._pix_skip = self.metric.block_mask_non_a(batch[1][0], tuple(_gt.shape[-2:]), _gt.device)
            else:
                self._pix_skip = self.metric.block_mask_skip(batch[1][0], tuple(_gt.shape[-2:]), _gt.device)
        # ★ 2026-11-08 誤差低的 tile 少算（metric vrs_mode）：本步要略過的 tile 併進同一張 pix_skip
        self.renderer._vrs_pix = False
        if hasattr(self.metric, "vrs_skip"):
            _v = self.metric.vrs_skip(batch[1][0], batch[1][1], global_step)
            if _v is not None:
                self._pix_skip = _v if self._pix_skip is None else (self._pix_skip | _v)
                self.renderer._vrs_pix = True
        # ★ 2026-11-11 逐貢獻深度上限（metric depth_cap_reg）：這一步要算時，渲染前先取上限圖，renderer.training_forward 讀它並改走完整路徑
        #   ★ 11-11 規格 2：density 的需求地圖補貨事件步也要上限圖（只出地圖、不加 loss）
        _dem = bool(hasattr(self.density_controller, "demand_map_step") and self.density_controller.demand_map_step(global_step))
        self._depth_cap = self.metric.depth_cap_map(batch, global_step, demand=_dem) if hasattr(self.metric, "depth_cap_map") else None
        # forward
        outputs = self(camera)
        _prof.mark("3 forward（光柵化）")
        # metrics
        metrics, prog_bar = self.metric.get_train_metrics(self, self.gaussian_model, global_step, batch, outputs)
        if self._is_w is not None and self._is_w != 1.0:
            metrics["loss"] = metrics["loss"] * self._is_w           # ★ 11-29 不偏重要性抽樣：期望的目標函數不變
            if "extra_loss" in metrics:
                metrics["extra_loss"] = metrics["extra_loss"] * self._is_w
        _prof.mark("4 loss（L1+SSIM+正則）")
        if self._train_log_due(global_step):
            self.log_metrics(metrics, prog_bar, prefix="train", on_step=True, on_epoch=False)
        _prof.mark("5 log_metrics")

        # invoke `before_backward` interface of density controller
        self.density_controller.before_backward(
            outputs=outputs,
            batch=batch,
            gaussian_model=self.gaussian_model,
            optimizers=self.gaussian_optimizers,
            global_step=global_step,
            pl_module=self,
        )
        # backward
        if self._split_backward_needed(metrics):
            self.manual_backward(metrics["loss"], retain_graph=True)
            grad_norm_avg = torch.norm(outputs["viewspace_points"].grad[outputs["visibility_filter"], :2], dim=-1, keepdim=True).mean()
            org_grad = outputs["viewspace_points"].grad.detach().clone()
            self.manual_backward(metrics["extra_loss"])
            grad_norm_avg_final = torch.norm(outputs["viewspace_points"].grad[outputs["visibility_filter"], :2], dim=-1, keepdim=True).mean()
            outputs["viewspace_points"].grad = org_grad * max(self.hparams["density"].densify_grad_scaler * grad_norm_avg_final / grad_norm_avg, 1.0)
        elif "extra_loss" in metrics:
            self.manual_backward(metrics["loss"] + metrics["extra_loss"])
        else:
            self.manual_backward(metrics["loss"])
        _prof.mark("6 backward")
        if _vis is not None:                                           # ★ 11-29 記這個視角的 |g|（除掉 w＝沒加權的）與配對數
            _gm = self.gaussian_model.gaussians["means"].grad
            _gn = float(_gm.norm()) / max(float(self._is_w or 1.0), 1e-12) if _gm is not None else None
            _pc = getattr(self.renderer, "_last_pairs_t", None)
            _vis.update(image_info[0], _gn, float(_pc) if _pc is not None else None)
            self.renderer._last_pairs_t = None

        self._finish_training_step(optimizers, schedulers, outputs, batch, global_step)
        _prof.end_step(self._prof_cls(global_step) if _prof.on else None)
        if _prof.on and _prof.steps % 200 == 0:
            _prof.report(os.path.join(self.hparams["output_path"], "step_cost.txt"),
                         self.gaussian_model.get_xyz.shape[0])

    def _prof_cls(self, global_step) -> str:
        """★ 11-13 規格 5 §1：逐段計時的步型＝光柵器路徑（renderer._prof_path）＋這一步是不是 density 的增生事件步。"""
        p = getattr(self.renderer, "_prof_path", "?")
        dc = self.density_controller
        cfg = getattr(dc, "config", None)
        iv = int(getattr(cfg, "densification_interval", 0) or 0)
        try:
            grow = dc._growing(global_step) if hasattr(dc, "_growing") else global_step < int(getattr(cfg, "densify_until_iter", 0) or 0)
        except Exception:
            grow = False
        if iv > 0 and global_step % iv == 0 and grow and global_step > int(getattr(cfg, "densify_from_iter", 0) or 0):
            return p + "＋增生事件"
        return p

    def _split_backward_needed(self, metrics) -> bool:
        """Does anything downstream read the viewspace gradient this step?

        `CityGSV2Metrics` splits the objective while densification runs so that the viewspace
        gradient, read between the two backwards, carries the SSIM term only -- the signal
        gradient-based ADC densifies on (CityGaussianV2's DGD).

        MCMC does not read that gradient; `mcmc_2dgs_density_controller.py:58` states it outright.
        For those configs the split costs an extra backward and a retained graph every step, and
        the retained graph is the "backward activation" term of the VRAM peak model on 6GB.
        Backwarding the sum instead is gradient-identical -- the split is a partition of one sum,
        asserted in `tests/split_backward_equivalence_test.py`.

        Measured on `oreg_0p002_b12` across `densify_until_iter` at constant N (it hits cap 1M at
        step 29,999): 1.420 it/s while splitting, 2.620 it/s after. That boundary also stops
        relocation and contribution pruning, so the split is only part of the 84.5%, but an extra
        backward is roughly +67% of a step's cost on its own.

        Conservative by default: any controller that reads the gradient keeps the old path.
        """
        if "extra_loss" not in metrics:
            return False
        reader = getattr(self.density_controller, "READS_VIEWSPACE_GRAD", True)
        return bool(reader)

    def _decide_num_strips(self, camera, global_step):
        """Number of K-strips for this step. Fixed (train_strips) unless dynamic_strips
        is on, in which case predict it from the CURRENT geometry's render load so most
        steps/views run K=1 (fast) and only high-load moments pay for strips (no quality
        change — K is loss-invariant). Predictive (this step's positions), not reactive,
        with a safety margin absorbing the projection-proxy error -> keeps robustness."""
        if not self.hparams["dynamic_strips"]:
            return self.hparams["train_strips"]
        from internal.utils.strip_cameras import estimate_render_load, predict_num_strips
        gm = self.gaussian_model
        if self._floats_per_point is None:
            self._floats_per_point = sum(
                int(torch.tensor(p.shape[1:]).prod()) if p.dim() > 1 else 1
                for p in gm.properties.values())
        load = estimate_render_load(gm.get_xyz.detach(), gm.get_scales().detach(), camera)
        k = predict_num_strips(
            load, gm.get_xyz.shape[0], self._floats_per_point,
            self.hparams["strip_vram_target_gb"], self.hparams["strip_v_os_gb"],
            self.hparams["strip_safety"], self.hparams["strip_max"])
        # live, flushed K log (conda-run buffers stdout, so [dynamic-K] prints are
        # invisible mid-run; this dedicated file is written+flushed every 100 steps
        # with the actual VRAM so we can watch K adapt and compare estimate vs reality)
        if self.trainer.global_step % 100 == 0 and self.global_rank == 0:
            import torch as _t
            alloc = _t.cuda.memory_allocated() / 2**30
            peak = _t.cuda.max_memory_allocated() / 2**30
            load_str = "MONSTER" if load == float("inf") else "%.0fM" % (load / 1e6)
            line = ("step %d N=%d load=%s -> K=%d | VRAM alloc=%.2fG peak=%.2fG\n"
                    % (global_step, gm.get_xyz.shape[0], load_str, k, alloc, peak))
            try:
                with open(os.path.join(self.hparams["output_path"], "dynk_K.log"), "a") as _f:
                    _f.write(line); _f.flush()
            except Exception:
                pass
            _t.cuda.reset_peak_memory_stats()
        # fragmentation defense: a high-K (monster) step allocates then frees a big
        # transient buffer; empty_cache returns it to CUDA so a later step's small
        # contiguous alloc doesn't fail on fragmentation (dynk's actual death: 50MB
        # request failed with 5.18G reserved). Only when K>1 (rare) -> negligible cost.
        if k > 1:
            import torch as _t
            _t.cuda.empty_cache()
        return k

    def _strip_forward_backward(self, camera, batch, global_step, K):
        """K-strip tiled forward+backward (route-2 camera crop, see strip_cameras.py).

        Per-strip backward frees each strip's activations before the next render, so
        the rasterizer/activation footprint is bounded by the largest strip (~1/K).
        Per-point regularizers stay exact: strip losses are weighted by h/H and the
        weights sum to 1. Image-space SSIM is computed per strip (boundary-window
        approximation, validated equivalent on the gsplat probe line). Notes:
        - density_controller.before_backward is not invoked (no-op for MCMC family);
        - the viewspace grad-rescale dance is skipped (MCMC ignores viewspace grads);
        - radii / visibility_filter / viewspace-grad are aggregated (max / or / SUM).

        ⚠ 2026-09-11：`viewspace_points.grad` 的跨條帶加總是**後來補的**。在那之前
        `outputs` 只保留最後一條帶，而 `absgrad_densify`（2026-08-25 加入，現行最佳配方的
        核心機制）正是從 `outputs["viewspace_points"].grad[:, 2]` 讀 `|g|`
        ⇒ K=6 時取樣權重只由畫面最下面 1/6 的殘差決定，沒出現在該帶的粒子 `|g|=0`、
        退化成 `probs = o`（等同 absgrad 沒開）。下方的 assert 擋不到，因為它只看
        `READS_VIEWSPACE_GRAD`，而 MCMC 是 False（那個旗標問的是「**兩次 backward 之間**
        要不要拿梯度」，absgrad 是在**全部 backward 之後**才讀，兩件事不同）。
        加總是正確的：條帶是**不相交的像素集合**，且每條的 loss 已乘上 `h/H`
        ⇒ 加權梯度之和 == 全幀梯度。
        """
        from internal.utils.strip_cameras import make_strip_camera, strip_bounds, crop_batch

        H = int(camera.height)
        agg_metrics, prog_bar = {}, {}
        agg_radii, agg_vis, last_outputs = None, None, None
        agg_vsgrad, last_vsgrad = None, None
        for v0, v1 in strip_bounds(H, K):
            cam_s = make_strip_camera(camera, v0, v1 - v0)
            outputs = self(cam_s)
            batch_s = crop_batch(batch, v0, v1, cam_s)
            metrics, prog_bar = self.metric.get_train_metrics(self, self.gaussian_model, global_step, batch_s, outputs)
            w = (v1 - v0) / H
            if self._split_backward_needed(metrics):
                self.manual_backward(metrics["loss"] * w, retain_graph=True)
                self.manual_backward(metrics["extra_loss"] * w)
            elif "extra_loss" in metrics:
                self.manual_backward((metrics["loss"] + metrics["extra_loss"]) * w)
            else:
                self.manual_backward(metrics["loss"] * w)
            for k, v in metrics.items():
                try:
                    v = float(v.detach()) if isinstance(v, torch.Tensor) else float(v)
                except (TypeError, ValueError):
                    continue
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v * w
            radii = outputs.get("radii", None)
            if radii is not None:
                agg_radii = radii if agg_radii is None else torch.maximum(agg_radii, radii)
            vis = outputs.get("visibility_filter", None)
            if vis is not None:
                agg_vis = vis if agg_vis is None else (agg_vis | vis)
            # 每條帶的 forward 各自產生一個 means2D（`torch.zeros_like(means, requires_grad=True)`）
            # => 各有自己的 .grad，條帶之間不共用。條帶是不相交的像素集合且 loss 已乘 h/H
            # => **相加**就是全幀梯度（.z 的 |g| 同理，它是逐像素 atomicAdd 上去的）。
            _vp = outputs.get("viewspace_points", None)
            _vg = getattr(_vp, "grad", None) if _vp is not None else None
            if _vg is not None:
                last_vsgrad = _vg.detach()
                agg_vsgrad = last_vsgrad.clone() if agg_vsgrad is None else agg_vsgrad + last_vsgrad
            last_outputs = outputs
        outputs = dict(last_outputs)
        # `outputs` is the LAST strip's dict; only the two fields that have a meaningful
        # cross-strip reduction are replaced. `radii` takes the max (a primitive's screen radius
        # does not depend on which strip saw it) and `visibility_filter` the OR.
        #
        # ⚠ Everything else in `outputs` -- `render`, `surf_depth`, `viewspace_points` and its
        # gradient -- still describes ONE strip. MCMC never reads them (its controllers touch no
        # `outputs[...]` field at all, verified 2026-08-06), so the mainline is unaffected. But a
        # GRADIENT-BASED density controller under K-strip would densify on the last strip's
        # viewspace gradient and silently ignore the rest of the frame. That combination is not
        # used and not supported; assert rather than let it run wrong.
        if agg_radii is not None:
            outputs["radii"] = agg_radii
        if agg_vis is not None:
            outputs["visibility_filter"] = agg_vis
        if agg_vsgrad is not None:
            vp_agg = torch.zeros_like(agg_vsgrad)
            vp_agg.grad = agg_vsgrad
            outputs["viewspace_points"] = vp_agg
            # 可觀測性鐵律：新機制必須印「✅首次觸發」，並出示修正前後的差
            if not getattr(self, "_strip_vsgrad_reported", False):
                self._strip_vsgrad_reported = True
                if getattr(self.hparams["density"], "absgrad_densify", 0) > 0 \
                        or getattr(self.hparams["density"], "absgrad_report", 0) > 0:
                    nz_last = int((last_vsgrad[:, 2] != 0).sum())
                    nz_agg = int((agg_vsgrad[:, 2] != 0).sum())
                    print(f"[K-strip] ✅ viewspace-grad 跨條帶加總首次觸發 K={K}："
                          f"|g| 非零粒子 最後一條帶 {nz_last:,} -> 全幀 {nz_agg:,} "
                          f"({nz_agg / max(nz_last, 1):.2f}x)。"
                          f"未修正前 absgrad 只看得到前者。", flush=True)
        assert not getattr(self.density_controller, "READS_VIEWSPACE_GRAD", True), (
            "K-strip training with a controller that needs the viewspace gradient BETWEEN the two "
            "backwards (READS_VIEWSPACE_GRAD): the strip path runs a single fused backward per "
            "strip, so that intermediate gradient never exists. Use K=1 or an MCMC controller.\n"
            "⚠ This assert does NOT cover `absgrad_densify`, which reads the viewspace gradient "
            "AFTER all backwards -- that case is handled by summing the per-strip grads above."
        )
        return outputs, agg_metrics, prog_bar

    def _finish_training_step(self, optimizers, schedulers, outputs, batch, global_step):
        # log learning rate and gaussian count every 100 iterations (without plus one step)
        if self.trainer.global_step % 100 == 0 and self.logger is not None:   # ★ 11-14 demo 模式 logger=false 時不記
            metrics_to_log = {
                "train/gaussians_count": self.gaussian_model.get_xyz.shape[0],
            }
            for opt_idx, opt in enumerate(optimizers):
                if opt is None:
                    continue
                for idx, param_group in enumerate(opt.param_groups):
                    param_group_name = param_group["name"] if "name" in param_group else str(idx)
                    metrics_to_log["lr/{}_{}".format(opt_idx, param_group_name)] = param_group["lr"]
            self.logger.log_metrics(
                metrics_to_log,
                step=self.trainer.global_step,
            )

        _prof = getattr(self, "_step_prof", None)
        # invoke `after_backward` interface of density controller
        self.density_controller.after_backward(
            outputs=outputs,
            batch=batch,
            gaussian_model=self.gaussian_model,
            optimizers=self.gaussian_optimizers,
            global_step=global_step,
            pl_module=self,
        )
        # invoke other hooks
        if _prof is not None:
            # density controller 的 after_backward：densify 事件（每 densification_interval 步）
            # 與每步都跑的累積（absgrad |g|、screen-size prune 的 _max_radii2D 等）都在這裡
            _prof.mark("7 density_controller.after_backward")

        for i in self.on_after_backward_hooks:
            i(outputs, batch, self.gaussian_model, global_step, self)
        if _prof is not None:
            _prof.mark("8 on_after_backward_hooks")

        # optimize
        _ng = float(self.hparams.get("means_normal_gain", 1.0) or 1.0)
        _m0 = self.gaussian_model.gaussians["means"].detach().clone() if _ng != 1.0 else None
        for optimizer in optimizers:
            optimizer.step()
        if _m0 is not None:                       # 在 MCMC 雜訊（on_train_batch_end）之前 => 只放大 optimizer 的更新
            normal_gain_step(self.gaussian_model.gaussians["means"], _m0, self.gaussian_model.gaussians["rotations"].detach(), _ng)
            if not getattr(self, "_ng_announced", False):
                self._ng_announced = True
                print(f"[normal-gain] ✅ 首次觸發 step {global_step}：位置更新只在面元法向 x{_ng:g}（切向照原樣）", flush=True)
        _pool = getattr(self.gaussian_model, "_outside_pool", None)
        if _pool is not None and _pool.trainable:
            _pool.step(self.gaussian_optimizers)          # A：池自己的 Adam（學習率跟主模型同名參數群）
        if _prof is not None:
            _prof.mark("9 optimizer.step")

        # schedule lr
        for scheduler in schedulers:
            scheduler.step()
        if _prof is not None:
            _prof.mark("10 scheduler.step")

    def light_gaussian_prune(self, global_step):
        # TODO: move elsewhere

        """
        LightGaussian prune
        """
        if global_step not in self.light_gaussian_hparams.prune_steps:
            return

        # 2DGS surfels have 2D scale and are incompatible with the gsplat-3D score path below
        # (gsplat asserts scales == (N, 3)) -> route to the native 2DGS importance prune.
        # Route by scale DIMENSION, not getter name (the runtime model exposes get_scaling but
        # it returns 2D scales for surfels).
        _get_scales = getattr(self.gaussian_model, "get_scales", None)
        _is_2dgs = callable(_get_scales) and _get_scales().shape[-1] == 2
        if _is_2dgs:
            from internal.utils.importance_prune_2dgs import native_2dgs_importance_prune
            prune_step_index = self.light_gaussian_hparams.prune_steps.index(global_step)
            prune_percent = self.light_gaussian_hparams.prune_percent * (self.light_gaussian_hparams.prune_decay ** prune_step_index)
            native_2dgs_importance_prune(self, prune_percent, self.light_gaussian_hparams.v_pow)
            return

        from internal.utils.light_gaussian import get_count_and_score
        from internal.utils.light_gaussian import calculate_v_imp_score
        from internal.utils.light_gaussian import get_prune_mask

        # try to detect whether anti aliased enabled
        try:
            anti_aliased = self.renderer.anti_aliased
        except:
            anti_aliased = False

        with torch.no_grad():
            count, score, _, _ = get_count_and_score(
                self.gaussian_model,
                self.trainer.datamodule.dataparser_outputs.train_set.cameras,
                anti_aliased,
            )
            v_list = calculate_v_imp_score(
                self.gaussian_model.get_scaling,
                score,
                self.light_gaussian_hparams.v_pow,
            )

            # TODO: `self.light_gaussian_hparams.prune_steps` should be sorted
            prune_step_index = self.light_gaussian_hparams.prune_steps.index(global_step)
            prune_percent = self.light_gaussian_hparams.prune_percent * (self.light_gaussian_hparams.prune_decay ** prune_step_index)
            prune_mask = get_prune_mask(prune_percent, v_list)

            print(f"number_of_gaussian={self.gaussian_model.get_xyz.shape[0]}, "
                  f"number_to_prune={prune_mask.sum().item()}, "
                  f"prune_percent={prune_percent}, "
                  f"anti_aliased={anti_aliased}")

            from internal.density_controllers.density_controller import Utils
            valid_points_mask = ~prune_mask  # `True` to keep
            self.gaussian_model.properties = Utils.prune_properties(valid_points_mask, self.gaussian_model, self.gaussian_optimizers)
            self.density_updated_by_renderer()

            print(f"number_of_gaussian_after_pruning={self.gaussian_model.get_xyz.shape[0]}")

    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int) -> None:
        # the value of `trainer.global_step` here
        # is the same as the local variable `global_step` in training_step
        global_step = self.trainer.global_step
        if global_step in (1, 50, 500) or self.is_final_step(global_step):
            from internal.utils.stage_timer import mark, record
            mark("第 {:,} 步結束".format(global_step))
            if self.is_final_step(global_step):
                record("steps", int(global_step))
                record("n_final", int(self.gaussian_model.n_gaussians))
                if torch.cuda.is_available():
                    record("peak_alloc_gb", round(torch.cuda.max_memory_allocated() / 2**30, 3))
                    record("peak_reserved_gb", round(torch.cuda.max_memory_reserved() / 2**30, 3))
        if getattr(self, "_skip_this_batch", False):
            # ★ 2026-11-05 採樣控制顆數跳過的那批：沒有 optimizer step（global_step 沒前進）=> trim 等「每 N 步」的事件不可再跑一次
            self._skip_this_batch = False
            super().on_train_batch_end(outputs, batch, batch_idx)
            return

        self.gaussian_model.on_train_batch_end(global_step, self)

        _prof = getattr(self, "_step_prof", None)
        if _prof is not None and _prof.on:
            import time as _t
            # ★ 2026-09-17 補：end_step 之後、trim 之前的 hook（gaussian_model.on_train_batch_end 等）
            #   原本**沒有歸到任何一段**（_prev_end 在 trim 後被覆寫）=> 補成第 12 段
            torch.cuda.synchronize()
            _c_tail = _t.perf_counter()
            if _prof._prev_end is not None:
                _prof._acc("12 on_train_batch_end（trim 之前的 hook）", None, (_c_tail - _prof._prev_end) * 1e3)
                _ta, _tr = _prof._mem()
                _prof._accmem("12 on_train_batch_end（trim 之前的 hook）", _ta, _tr)
            _e0 = torch.cuda.Event(enable_timing=True); _e0.record(); _c0 = _t.perf_counter()
            self.renderer.after_training_step(self.trainer.global_step, self)
            _e1 = torch.cuda.Event(enable_timing=True); _e1.record()
            torch.cuda.synchronize()
            _dt = (_t.perf_counter() - _c0) * 1e3
            _pa, _pr = _prof._mem()
            # 只在它真的做事的步數上累計（其餘步是 early-return，~0 ms）=> 觸發次數才有意義
            if _dt > 1.0:
                _prof._acc("11 週期性 trim pass（after_training_step）", _e0.elapsed_time(_e1), _dt)
                _prof._accmem("11 週期性 trim pass（after_training_step）", _pa, _pr)
            _prof._prev_end = _t.perf_counter()
        else:
            self.renderer.after_training_step(self.trainer.global_step, self)

        self.light_gaussian_prune(global_step)

        for i in self.on_train_batch_end_hooks:
            i(outputs, batch, self.gaussian_model, global_step, self)
        if _prof is not None and _prof.on and _prof._prev_end is not None:
            # ★ 11-13 規格 5 §1：trim 之後的 light_gaussian_prune＋on_train_batch_end hooks（MCMC 雜訊、兩輪流程的面內限制等）
            #   原本整段算在下一步的『迴圈外』裡；這裡只另記一個「其中」數（不移動 _prev_end => 真實步時間的定義不變）
            import time as _t
            torch.cuda.synchronize()
            _prof.sub_acc("on_train_batch_end hooks（MCMC 雜訊／面內限制等）", (_t.perf_counter() - _prof._prev_end) * 1e3)

        if self.hparams.get("cap_ctrl", False):
            _f, _iv = int(self.hparams.get("cap_ctrl_from", 6000)), max(1, int(self.hparams.get("cap_ctrl_interval", 1500)))
            if _f <= global_step <= self._cap_ctrl_until() and (global_step - _f) % _iv == 0:
                self._cap_ctrl_check(global_step)

        super().on_train_batch_end(outputs, batch, batch_idx)

    def on_validation_batch_start(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        super().on_validation_batch_start(batch, batch_idx, dataloader_idx)
        if self.web_viewer is not None:
            self.web_viewer.validation_step(
                self.gaussian_model,
                self.renderer,
                self._fixed_background_color(),
                batch_idx,
            )

    def validation_step(self, batch, batch_idx, name: str = "val"):
        camera, image_info, _ = batch
        gt_image = image_info[1]

        # forward
        if self.hparams["test_speed"]:
            torch.cuda.synchronize()
            start = time.time()
            outputs = self(camera)
            torch.cuda.synchronize()
            end = time.time()

            metrics, prog_bar = self.metric.get_validate_metrics(self, self.gaussian_model, batch, outputs)
            prog_bar["time(s)"] = True
            metrics["time(s)"] = torch.tensor(end - start)
        else:
            outputs = self(camera)
            metrics, prog_bar = self.metric.get_validate_metrics(self, self.gaussian_model, batch, outputs)
        self.log_metrics(metrics, prog_bar, prefix=name, on_step=False, on_epoch=True)
        self.val_metrics.append((image_info[0], metrics))

        # write validation image
        if self.trainer.global_rank == 0 and self.hparams["save_val_output"] is True and (
                self.hparams["max_save_val_output"] < 0 or batch_idx < self.hparams["max_save_val_output"]
        ):
            output_images = []
            if self.renderer_output_types is None:
                output_images.append(outputs["render"].cpu())
            else:
                for i in self.renderer_output_types:
                    output_images.append(self.renderer_output_visualizers[i](outputs).cpu())
            if "extra_image" in outputs:
                output_images.append(outputs["extra_image"].cpu())
            self.image_queue.put({
                "output_images": output_images,
                "gt_image": gt_image.cpu(),
                "stage": name,
                "image_name": image_info[0],
                "epoch": max(self.trainer.current_epoch, self.restored_epoch),
                "step": max(self.trainer.global_step, self.restored_global_step),
            })

            # if self.log_image is not None:
            #     grid = torchvision.utils.make_grid(torch.concat([outputs["render"], gt_image], dim=-1))
            #     self.log_image(
            #         tag="{}_images/{}".format(name, image_info[0].replace("/", "_")),
            #         image_tensor=grid,
            #     )
            #
            # image_output_path = os.path.join(
            #     self.hparams["output_path"],
            #     name,
            #     "epoch={}-step={}".format(
            #         max(self.trainer.current_epoch, self.restored_epoch),
            #         max(self.trainer.global_step, self.restored_global_step),
            #     ),
            #     "{}.png".format(image_info[0].replace("/", "_"))
            # )
            # os.makedirs(os.path.dirname(image_output_path), exist_ok=True)
            # torchvision.utils.save_image(
            #     torch.concat([outputs["render"], gt_image], dim=-1),
            #     image_output_path,
            # )

    def on_validation_epoch_start(self) -> None:
        super().on_validation_epoch_start()
        if self.hparams["save_val_output"] is True:
            from internal.utils.visualizers import Visualizers
            self.renderer_output_visualizers = Visualizers.get_simplified_visualizer_by_renderer_output_info(self.renderer.get_available_outputs())

            for i in range(self.max_image_saving_threads):
                thread = threading.Thread(target=self.save_images)
                self.image_saving_threads.append(thread)
                thread.start()

    def on_validation_epoch_end(self, name="val") -> None:
        super().on_validation_epoch_end()
        for i in range(len(self.image_saving_threads)):
            self.image_queue.put(None)
        for i in self.image_saving_threads:
            i.join()
        self.image_saving_threads = []
        with open(os.path.join(self.hparams["output_path"], "results.txt"),'w') as file:
            for k in sorted (self._trainer.logged_metrics.keys()):
                file.write("%s: %s, \n" % (k, self._trainer.logged_metrics[k].item()))

        # best-val tracking (2026-07-21): record the peak val/psnr + step so downstream
        # knows if the LAST checkpoint is the best one. For the current 60k recipe the
        # harvest jump makes last==best (no-op), but this is the safety net for held-out
        # eval where late overfitting could make an intermediate step genuinely best.
        # Lightweight by design: records step/psnr only, does not auto-save a checkpoint.
        if name == "val" and "val/psnr" in self._trainer.logged_metrics and self.global_rank == 0:
            cur = float(self._trainer.logged_metrics["val/psnr"].item())
            step = max(self.trainer.global_step, self.restored_global_step)
            if cur > self._best_val_psnr:
                self._best_val_psnr = cur
                self._best_val_step = step
                with open(os.path.join(self.hparams["output_path"], "best_val.txt"), "w") as f:
                    f.write("best_val_psnr: %.4f\nbest_val_step: %d\n" % (cur, step))
                    nearest = min(self.hparams["save_iterations"], key=lambda s: abs(s - step)) \
                        if self.hparams["save_iterations"] else step
                    f.write("nearest_saved_ckpt_step: %d\n" % nearest)

        # save metrics
        if self.hparams["save_val_metrics"] is True and self.global_rank == 0 and len(self.val_metrics) > 0:
            metrics_output_dir = os.path.join(self.hparams["output_path"], "metrics")
            os.makedirs(metrics_output_dir, exist_ok=True)
            step = max(self.trainer.global_step, self.restored_global_step)

            metric_list_key_by_name = {}  # [metric_name] = metric_value_list
            metric_fields = list(self.val_metrics[0][1].keys())
            for i in metric_fields:
                metric_list_key_by_name[i] = []

            with open(os.path.join(metrics_output_dir, f"{name}-step={step}.csv"), "w") as f:
                metrics_writer = csv.writer(f)
                metrics_writer.writerow(["name"] + list(metric_fields))

                for image_name, metrics in self.val_metrics:
                    metric_row = [image_name]
                    for metric_name in metric_fields:
                        metric_list_key_by_name[metric_name].append(metrics[metric_name])
                        metric_row.append("{:.8f}".format(metrics[metric_name].item()))
                    metrics_writer.writerow(metric_row)

                # calculate mean metrics
                metrics_writer.writerow([""] + ["" for _ in range(len(metric_fields))])
                mean_metrics = ["MEAN"]
                for i in metric_fields:
                    mean_metrics.append("{:.8f}".format(torch.stack(metric_list_key_by_name[i]).mean(dim=0).item()))
                metrics_writer.writerow(mean_metrics)

        self.val_metrics.clear()

    def on_test_epoch_start(self) -> None:
        super().on_test_epoch_start()
        self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        super().on_test_epoch_end()
        self.on_validation_epoch_end(name="test")

    def save_images(self):
        while True:
            item = self.image_queue.get()
            if item is None:
                break

            try:
                image_list = [item["gt_image"]]
                for i in item["output_images"]:
                    image_list.append(i)
                image = torch.concat(image_list, dim=-1)

                if self.log_image is not None:
                    grid = torchvision.utils.make_grid(image)
                    self.log_image(
                        tag="{}_images/{}".format(item["stage"], item["image_name"].replace("/", "_")),
                        image_tensor=grid,
                    )

                image_output_path = os.path.join(
                    self.hparams["output_path"],
                    item["stage"],
                    "epoch={}-step={}".format(
                        item["epoch"],
                        item["step"],
                    ),
                    "{}.png".format(item["image_name"].replace("/", "_"))
                )
                os.makedirs(os.path.dirname(image_output_path), exist_ok=True)
                torchvision.utils.save_image(
                    image,
                    image_output_path,
                )
            except:
                traceback.print_exc()

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx, name="test")

    def on_fit_start(self) -> None:   # ★ 11-14 啟動拆解：setup 之後、建 loader 之前那段
        from internal.utils.stage_timer import mark
        mark("on_fit_start（模型已上 GPU、優化器已建）")

    def configure_optimizers(self):
        from internal.utils.stage_timer import mark
        mark("configure_optimizers 開始")
        # initialize lists that store optimizers and schedulers
        optimizers = []
        schedulers = []

        def add_optimizers_and_schedulers(new_optimizers, new_schedulers):
            nonlocal optimizers
            nonlocal schedulers

            if new_optimizers is not None:
                if isinstance(new_optimizers, list):
                    optimizers += new_optimizers
                else:
                    optimizers.append(new_optimizers)
            if new_schedulers is not None:
                if isinstance(new_schedulers, list):
                    schedulers += new_schedulers
                else:
                    schedulers.append(new_schedulers)

        # gaussian model optimizer and scheduler setup
        gaussian_optimizers, gaussian_schedulers = self.gaussian_model.training_setup(self)
        self.gaussian_optimizers = gaussian_optimizers
        if isinstance(self.gaussian_optimizers, list) is False:
            self.gaussian_optimizers = [self.gaussian_optimizers]
        add_optimizers_and_schedulers(gaussian_optimizers, gaussian_schedulers)
        # add frozen Gaussians
        if self.frozen_gaussians is not None:
            from internal.utils.gaussian_containers import HasExtraParameters
            self.gaussian_model.gaussians = HasExtraParameters(self.frozen_gaussians, self.gaussian_model.gaussians)

        # renderer optimizer and scheduler setup
        renderer_optimizer, renderer_scheduler = self.renderer.training_setup(self)
        add_optimizers_and_schedulers(renderer_optimizer, renderer_scheduler)

        # metric optimizer and scheduler setup
        metric_optimizer, metric_scheduler = self.metric.training_setup(self)
        add_optimizers_and_schedulers(metric_optimizer, metric_scheduler)

        return optimizers, schedulers

    def density_updated_by_renderer(self):
        self.density_controller.after_density_changed(self.gaussian_model, self.gaussian_optimizers, self)

    def save_gaussians(self):
        is_mp_strategy = isinstance(self.trainer.strategy, internal.mp_strategy.MPStrategy)
        if self.trainer.global_rank != 0 and is_mp_strategy is False:
            return

        if self.hparams["save_ply"] is True:
            from internal.utils.gaussian_utils import GaussianPlyUtils
            # save ply file
            filename = "point_cloud.ply"
            # if self.trainer.global_rank != 0:
            #     filename = "point_cloud_{}.ply".format(self.trainer.global_rank)
            with torch.no_grad():
                output_dir = os.path.join(self.hparams["output_path"], "point_cloud",
                                          "iteration_{}".format(self.trainer.global_step))
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, filename)
                _props = dict(self.gaussian_model.properties)
                if getattr(self.gaussian_model, "_sh_U", None) is not None:       # ★ 40 §1.6 還原 15 維
                    _props["shs_rest"] = torch.einsum("lj,njc->nlc", self.gaussian_model._sh_U, _props["shs_rest"])
                    if _props["shs_rest"].shape[-1] == 1:   # ★ 11-29 白色秩 1
                        _props["shs_rest"] = _props["shs_rest"].expand(-1, -1, 3).contiguous()
                GaussianPlyUtils.load_from_model_properties(_props, sh_degree=self.gaussian_model.max_sh_degree).to_ply_format().save_to_ply(output_path + ".tmp")
                os.rename(output_path + ".tmp", output_path)

            print("Gaussians saved to {}".format(output_path))

        # save checkpoint
        checkpoint_name_suffix = ""
        if is_mp_strategy is True:
            checkpoint_name_suffix = f"-rank={self.global_rank}"

        checkpoint_path = os.path.join(
            self.hparams["output_path"],
            "checkpoints",
            "epoch={}-step={}{}.ckpt".format(self.trainer.current_epoch, self.trainer.global_step, checkpoint_name_suffix),
        )
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        self.trainer.save_checkpoint(checkpoint_path)
        # ★ 2026-09-17 使用者決定：預設**不再**輸出 -xyz_rgb.ply —— 它只有 xyz＋法線＋RGB（27 B/顆），
        #   不是可渲染的 Gaussian 模型，每個 60k 跑次卻存 6 份（約 300 MB）。要恢復：CITYGS_EXPORT_XYZ_RGB_PLY=1
        if os.environ.get("CITYGS_EXPORT_XYZ_RGB_PLY", "") != "1":
            if not getattr(self, "_xyz_rgb_ply_note", False):
                self._xyz_rgb_ply_note = True
                print("[ckpt] -xyz_rgb.ply 不再輸出（CITYGS_EXPORT_XYZ_RGB_PLY=1 可恢復）", flush=True)
        else:
          with torch.no_grad():
            xyz = self.gaussian_model.get_xyz
            rgb = eval_sh(0, self.gaussian_model.get_features[:, :1, :].transpose(1, 2), None)
            store_ply(os.path.join(
                self.hparams["output_path"],
                "checkpoints",
                "epoch={}-step={}{}-xyz_rgb.ply".format(self.trainer.current_epoch, self.trainer.global_step, checkpoint_name_suffix),
            ), xyz.cpu().numpy(), ((rgb + 0.5).clamp(min=0., max=1.) * 255).to(torch.int).cpu().numpy())
        print("Checkpoint saved to {}".format(checkpoint_path))

    def set_datamodule_device(self, device):
        # whether trainer exists
        try:
            self.trainer
        except RuntimeError:
            return

        datamodule = getattr(self.trainer, "datamodule", None)
        if datamodule is None:
            return
        datamodule.set_device(device)

    def _on_device_updated(self):
        self.metric.on_parameter_move(device=self.device)
        self.set_datamodule_device(self.device)

    def to(self, *args: Any, **kwargs: Any) -> Self:
        super().to(*args, **kwargs)

        self._on_device_updated()

        return self

    def cuda(self, device: Optional[Union[torch.device, int]] = None) -> Self:
        super().cuda(device)

        self._on_device_updated()

        return self

    def cpu(self) -> Self:
        super().cpu()

        self._on_device_updated()

        return self
