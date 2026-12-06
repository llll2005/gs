"""12-06 海報流程圖「合併輸出」主圖：用合併模型從高空斜看整座城市（世界 +z 朝上），幾個方位角各算繪一張。
用法（lab）：python tools/probe/render_overview_1206.py --ckpt outputs/lab/fs1206_cl3/checkpoints/merged.ckpt --out logs/poster_overview"""
import argparse, os, sys, math
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from internal.utils.gaussian_model_loader import GaussianModelLoader
from internal.cameras.cameras import Cameras
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--W", type=int, default=1600); ap.add_argument("--H", type=int, default=1200); ap.add_argument("--fov", type=float, default=50)
ap.add_argument("--dist", type=float, default=0.95); ap.add_argument("--elev", type=float, default=42); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = "cuda"
model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(a.ckpt, dev, eval_mode=True)
xyz = model.get_xyz.detach().cpu().numpy()
lo, hi = np.percentile(xyz, 2, 0), np.percentile(xyz, 98, 0); c = (lo + hi) / 2; c[2] = np.percentile(xyz[:, 2], 30)
ext = float(max(hi[0] - lo[0], hi[1] - lo[1])); print("中心", c, "範圍", ext)
f = a.W / 2 / math.tan(math.radians(a.fov) / 2); up = np.array([0, 0, 1.0])
for az in (200, 235, 270, 305):
    e = math.radians(a.elev); r = a.dist * ext
    eye = c + r * np.array([math.cos(math.radians(az)) * math.cos(e), math.sin(math.radians(az)) * math.cos(e), math.sin(e)])
    fw = c - eye; fw /= np.linalg.norm(fw); rt = np.cross(fw, up); rt /= np.linalg.norm(rt); dn = np.cross(fw, rt)
    R = np.stack([rt, dn, fw]); T = -R @ eye
    t = lambda x, d=torch.float32: torch.tensor(np.array(x), dtype=d)
    cam = Cameras(R=t([R]), T=t([T]), fx=t([f]), fy=t([f]), cx=t([a.W / 2]), cy=t([a.H / 2]),
                  width=t([a.W]).to(torch.int16), height=t([a.H]).to(torch.int16), appearance_id=torch.zeros(1, dtype=torch.int),
                  normalized_appearance_id=torch.zeros(1), distortion_params=None, camera_type=torch.zeros(1, dtype=torch.int8))
    with torch.no_grad():
        out = renderer(cam[0].to_device(dev), model, bg_color=torch.ones(3, device=dev))
    rgb = (out["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(rgb).save(f"{a.out}/overview_az{az}.png"); print("->", az)
