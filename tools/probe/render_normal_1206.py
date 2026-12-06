"""12-06 海報流程圖 v5「表面幾何」小圖：用合併模型在 MatrixCity 測試視角算繪 RGB 與表面法向（2DGS 的 rend_normal），存 PNG。
用法（lab）：python tools/probe/render_normal_1206.py --ckpt outputs/lab/fs1206_cl3/checkpoints/merged.ckpt --names 0466.png 0711.png --out logs/poster_normal"""
import argparse, os, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from internal.utils.gaussian_model_loader import GaussianModelLoader
from eval_official_test import load_test_cameras
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--names", nargs="+", required=True)
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2"); ap.add_argument("--down_sample", type=float, default=1.2)
ap.add_argument("--out", required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = "cuda"
names, cams = load_test_cameras(a.test_dir, a.down_sample)
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, dev, eval_mode=True)
bg = torch.zeros(3, device=dev)
with torch.no_grad():
    for n in a.names:
        i = names.index(n); out = renderer(cams[i].to_device(dev), model, bg_color=bg)
        print(n, sorted(k for k in out.keys() if torch.is_tensor(out[k]))[:20])
        rgb = (out["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(rgb).save(f"{a.out}/{n[:-4]}_rgb.png")
        nk = next((k for k in ("rend_normal", "normal", "surf_normal") if k in out and torch.is_tensor(out[k])), None)
        if nk is None: print("  ⚠ 沒有法向輸出"); continue
        nm = out[nk]; al = out.get("rend_alpha", torch.ones_like(nm[:1]))
        nm = torch.nn.functional.normalize(nm, dim=0)
        img = ((nm * 0.5 + 0.5).clamp(0, 1) * al.clamp(0, 1) + (1 - al.clamp(0, 1)) * 1.0).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((img * 255).astype(np.uint8)).save(f"{a.out}/{n[:-4]}_{nk}.png"); print("  ->", nk)
