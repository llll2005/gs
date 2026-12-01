"""12-01 Depth Anything V2 用 FP16 推論：誤差與省下的時間（不改資料；Gemini 提問包 Q6B，紀錄/給Gemini_現行算法優化_1130.md §6）。

同一批訓練影像，各跑 FP32（現行 utils/run_depth_anything_v2.py 的做法）與 FP16（torch.autocast），比：
  時間：每張的模型推論（infer_image，含前處理與插值；逐張同步）
  差異：原始輸出（相對逆深度）的相對差 |d16 − d32| / d32；存檔用的 min-max 正規化圖的絕對差
判準（下游不用重驗的條件）：FP16 與 FP32 的差要遠小於 SfM 三角形校正後的深度誤差（中位 0.15%，紀錄 tri_depth_1111）。
用法（lab，cwd＝gs，[solo]）：python tools/probe/da2_fp16_1201.py [--n 120]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--image_dir", default="data/matrix_city/aerial/train/block_all/input")
ap.add_argument("--n", type=int, default=120, help="均勻取幾張")
ap.add_argument("--input_size", type=int, default=518)
ap.add_argument("--encoder", default="vitl")
ap.add_argument("--da2_path", default=os.path.join("utils", "Depth-Anything-V2"))
a = ap.parse_args()

sys.path.insert(0, a.da2_path); sys.path.append(".")      # 本機：套件在 repo 根目錄的 depth_anything_v2 符號連結；lab：在 da2_path 裡
from depth_anything_v2.dpt import DepthAnythingV2

cfg = {'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
       'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
       'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}}[a.encoder]
m = DepthAnythingV2(**cfg)
m.load_state_dict(torch.load(f'{a.da2_path}/checkpoints/depth_anything_v2_{a.encoder}.pth', map_location='cpu'))
m = m.cuda().eval()

files = sorted(f for f in os.listdir(a.image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
sel = [files[int(round(j))] for j in np.linspace(0, len(files) - 1, min(a.n, len(files)))]
print(f"[影像] {a.image_dir}：{len(files):,} 張 => 均勻取 {len(sel)} 張；encoder {a.encoder}、input_size {a.input_size}", flush=True)


def run(img, half):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        d = m.infer_image(img, a.input_size)
    torch.cuda.synchronize()
    return np.asarray(d, dtype=np.float32), (time.perf_counter() - t0) * 1e3


def norm(d):
    return (d - d.min()) / max(float(d.max() - d.min()), 1e-12)


img0 = cv2.imread(os.path.join(a.image_dir, sel[0]))
for _ in range(3):        # 暖機（cudnn 選 kernel）
    run(img0, False); run(img0, True)
t32, t16, rel_med, rel_p99, rel_max, nabs_p99, nabs_max = [], [], [], [], [], [], []
rel_all = []
for k, f in enumerate(sel):
    img = cv2.imread(os.path.join(a.image_dir, f))
    d32, ta = run(img, False)
    d16, tb = run(img, True)
    t32.append(ta); t16.append(tb)
    ok = d32 > 1e-6 * float(d32.max())
    r = np.abs(d16 - d32)[ok] / d32[ok]
    rel_med.append(float(np.median(r))); rel_p99.append(float(np.percentile(r, 99))); rel_max.append(float(r.max()))
    rel_all.append(r[:: max(1, r.size // 20000)])
    na = np.abs(norm(d16) - norm(d32))
    nabs_p99.append(float(np.percentile(na, 99))); nabs_max.append(float(na.max()))
    if (k + 1) % 40 == 0:
        print(f"  {k + 1}/{len(sel)}", flush=True)
R = np.concatenate(rel_all)
print(f"[時間] 每張中位：FP32 {np.median(t32):.1f} ms、FP16 {np.median(t16):.1f} ms（{100 * (np.median(t16) / np.median(t32) - 1):+.1f}%）"
      f"｜全 {len(files):,} 張推估：FP32 {np.median(t32) * len(files) / 6e4:.1f} 分、FP16 {np.median(t16) * len(files) / 6e4:.1f} 分", flush=True)
print(f"[差異] 原始輸出相對差（全部像素抽樣）：中位 {100 * np.median(R):.4f}%、p90 {100 * np.percentile(R, 90):.4f}%、p99 {100 * np.percentile(R, 99):.4f}%、"
      f"p99.9 {100 * np.percentile(R, 99.9):.4f}%｜逐張最大的中位 {100 * np.median(rel_max):.3f}%、最壞一張 {100 * max(rel_max):.3f}%", flush=True)
print(f"[差異] 存檔的正規化圖絕對差：逐張 p99 的中位 {np.median(nabs_p99):.2e}、最壞一張最大 {max(nabs_max):.2e}", flush=True)
print(f"[判讀] 對照 SfM 三角形校正後的深度誤差中位 0.15%：FP16 的差中位 {100 * np.median(R):.4f}% => "
      f"{'遠小於（<1/10），下游可不重驗' if np.median(R) < 0.00015 else '不夠小，要重驗下游'}", flush=True)
print("DONE", flush=True)
