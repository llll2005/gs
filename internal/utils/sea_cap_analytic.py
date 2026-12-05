"""★ 2026-12-05 解析海面上限圖（使用者「那就作吧」；取代 `tools/make_sea_object.py --masks` 寫的逐張 `cap_b<b>/` 檔）。

原本：資料準備第 10 步對每塊每張影像寫 `<影像名>.npy`（共識平面逆深度，float16）＋`_k.png`（寬遮罩＝2），
訓練時 `mcmc_citygsv2_metrics._cap_plane_apply` 讀檔、補到還沒有上限的像素。12 個海塊共約 2.7 萬個檔。
現在：訓練時在 GPU 上用同一個海面物件（`sea_object_v9/block_<b>.npz` 的平面、格子、海面格 keys、遠海各層 keys）
直接算同一張圖（make_sea_object.py l.522～537 的同一套算式），不寫檔、不讀檔。

逐像素（解析度＝深度先驗的原解析度，與原本的檔相同）：
  射線 d = (((u+0.5)/sx − cx)/fx, ((v+0.5)/sy − cy)/fy, 1)（相機座標，第三分量 1 => 解出來的 z 就是相機前方深度，不是沿射線的距離）
  平面 n·X = c 轉到相機座標：nc = R n、cc = c + nc·t；z = cc / (d·nc)，z > 0 才算打到
  交點世界座標 Xw = (d z − t) R（R＝世界到相機）；格子 (i, j) = floor((Xw − origin)·e1 / g)、floor((Xw − origin)·e2 / g)
  寬遮罩 = 打到 ∧（(i, j) 是海面格 ∨ 落在任一層遠海格（邊長 g·2^L））∧ ¬（校正深度可靠 ∧ 校正深度 < z·(1 − margin)）
  輸出：逆深度 1/z（寬遮罩外 0，float16）、種類（寬遮罩＝2）——與原本 `_cap_plane_load` 回傳的格式相同。
差異：原本用 COLMAP 的 float64 位姿、numpy；這裡用訓練相機（float32 存的位姿、縮放後的內參）在 GPU 上以 float64 算
=> 只有格子邊界上極少數像素可能不同（`tools/check_sea_cap_analytic.py` 量）。
"""
import numpy as np
import torch


class SeaCapAnalytic:
    def __init__(self, obj_path: str, margin: float = 0.01):
        z = np.load(obj_path)
        self.path = obj_path
        self.n1 = np.asarray(z["n"], np.float64)
        self.c1 = float(z["c"])
        self.org = np.asarray(z["origin"], np.float64)
        self.e1 = np.asarray(z["e1"], np.float64)
        self.e2 = np.asarray(z["e2"], np.float64)
        self.g = float(z["g"])
        self.base = int(z["base"]) if "base" in z.files else 1000003
        self.keys = np.sort(np.asarray(z["keys"], np.int64))
        self.far = []
        if "far_L" in z.files:
            for L in np.asarray(z["far_L"]).tolist():
                k = f"far_keys_{int(L)}"
                if k in z.files and len(z[k]):
                    self.far.append((int(L), np.sort(np.asarray(z[k], np.int64))))
        self.margin = float(margin)
        self._dev = None

    def _to(self, dev):
        if self._dev != dev:
            f = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
            self._n1, self._org, self._e1, self._e2 = f(self.n1), f(self.org), f(self.e1), f(self.e2)
            self._keys = torch.as_tensor(self.keys, device=dev)
            self._far = [(L, torch.as_tensor(k, device=dev)) for L, k in self.far]
            self._dev = dev

    @staticmethod
    def _member(keys: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        if keys.numel() == 0:
            return torch.zeros_like(k, dtype=torch.bool)
        flat = k.reshape(-1)
        p = torch.searchsorted(keys, flat).clamp_max(keys.numel() - 1)
        return (keys[p] == flat).reshape(k.shape)

    @torch.no_grad()
    def compute(self, R, T, fx, fy, cx, cy, width, height, inv_prior: torch.Tensor):
        """R［3,3］世界到相機、T［3］；內參與 width／height 同一個尺度即可（任何解析度）；
        inv_prior［H, W］＝訓練用的校正逆深度（不可靠的像素已經是 0，dataparser load_depth）。回傳 (逆深度 float16［H, W］, 種類 uint8［H, W］)。"""
        dev = inv_prior.device
        self._to(dev)
        dt = torch.float64
        H, Wd = int(inv_prior.shape[-2]), int(inv_prior.shape[-1])
        R = torch.as_tensor(R, device=dev).to(dt).reshape(3, 3)
        t = torch.as_tensor(T, device=dev).to(dt).reshape(3)
        fx, fy, cx, cy = float(fx), float(fy), float(cx), float(cy)
        sx, sy = Wd / float(width), H / float(height)
        vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=dt), torch.arange(Wd, device=dev, dtype=dt), indexing="ij")
        d = torch.stack([((uu + 0.5) / sx - cx) / fx, ((vv + 0.5) / sy - cy) / fy, torch.ones_like(uu)], -1)   # [H, W, 3]
        nc = R @ self._n1
        cc = self.c1 + torch.dot(nc, t)
        den = (d * nc).sum(-1)
        good = den.abs() > 1e-12
        z = torch.where(good, cc / torch.where(good, den, torch.ones_like(den)), torch.full_like(den, float("nan")))
        ok = torch.isfinite(z) & (z > 0)
        zz = torch.where(ok, z, torch.zeros_like(z))
        Xw = (d * zz[..., None] - t) @ R
        q = Xw - self._org
        a1 = (q * self._e1).sum(-1)
        a2 = (q * self._e2).sum(-1)

        def hit(gL, keysL):
            i = torch.floor(a1 / gL).to(torch.int64)
            j = torch.floor(a2 / gL).to(torch.int64)
            return self._member(keysL, i * self.base + j)

        wide = ok & hit(self.g, self._keys)
        for L, kL in self._far:
            wide |= ok & hit(self.g * 2 ** L, kL)
        inv = inv_prior.reshape(H, Wd).to(dev).to(dt)
        rel = inv > 1e-6
        zt = torch.where(rel, 1.0 / inv.clamp_min(1e-9), torch.full_like(inv, float("inf")))
        wide &= ~(rel & (zt < zz * (1 - self.margin)))
        pinv = torch.where(wide, 1.0 / torch.where(ok, z, torch.ones_like(z)), torch.zeros_like(z))
        return pinv.to(torch.float16), wide.to(torch.uint8) * 2
