"""12-07 PPT 結果投影片（定性對比）：CityGaussianV2 vs 我們，同一批視角的 RGB 算繪＋表面法向。
1) 兩個模型都把 MatrixCity 741 幀測試視角算一遍、逐幀 PSNR（同 eval_official_test.py：黑底、clamp、GT 用 images_1.2 同名圖）
   => 存 <out>/psnr_<tag>.csv；兩邊平均要對上全場景評測（我們 28.139、CityGS 27.261），對不上就是載錯模型。
2) 候選視角＝我們贏最多的前 --top 幀＋贏幅接近中位數的 --mid 幀（避免只挑最好看的）＋ --views 指定的幀；
   海岸＝tools/video_paths.py 的 coast 路線（configs/video_paths_matrixcity_aerial.npz）每 --coast_step 幀取一幀。
3) 每個候選存全解析度 JPEG：<名>_gt.jpg／<名>_<tag>_rgb.jpg／<名>_<tag>_nrm.jpg，另外每 8 個候選拼一張小圖 sheet_*.jpg（下載挑圖用）。
用法（lab；我們的 ckpt 有 bwd_wcut => PYTHONPATH 要有 bwc1206 光柵器）：
  python tools/probe/render_compare_1207.py --ours outputs/lab/fs1207_final/checkpoints/merged.ckpt \
    --citygs ../cityGS_origin/outputs/citygsv2_mc_aerial_sh2_trim/checkpoints/epoch=6-step=30000.ckpt --out logs/cmp1207"""
import argparse, copy, gc, os, sys
import numpy as np, torch
from PIL import Image, ImageDraw
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from internal.utils.gaussian_model_loader import GaussianModelLoader
from eval_official_test import load_test_cameras

ap = argparse.ArgumentParser()
ap.add_argument("--ours", required=True); ap.add_argument("--citygs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2"); ap.add_argument("--down_sample", type=float, default=1.2)
ap.add_argument("--top", type=int, default=24); ap.add_argument("--mid", type=int, default=16)
ap.add_argument("--views", nargs="*", default=["0017", "0108", "0179", "0257", "0302", "0412", "0466", "0711"])
ap.add_argument("--paths", default="configs/video_paths_matrixcity_aerial.npz"); ap.add_argument("--coast_step", type=int, default=60)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = "cuda"
names, cams = load_test_cameras(a.test_dir, a.down_sample)
img_dir = os.path.join(a.test_dir, "images_1.2")
bg = torch.zeros(3, device=dev)
coast = np.load(a.paths)["coast"].astype(np.float64)[::a.coast_step]

def load(ck):
    m, r, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(ck, dev, eval_mode=True)
    print(f"[模型] {ck}：N={m.get_xyz.shape[0]:,}", flush=True); return m, r

def gt_of(i, like):
    pil = Image.open(os.path.join(img_dir, names[i])).convert("RGB")
    if pil.size != (like.shape[2], like.shape[1]): pil = pil.resize((like.shape[2], like.shape[1]), Image.LANCZOS)
    return torch.from_numpy(np.array(pil, np.uint8)).float().permute(2, 0, 1).to(dev) / 255.

def coast_cam(c2w):
    cam = copy.copy(cams[0].to_device(dev))
    cam.world_to_camera = torch.from_numpy(np.linalg.inv(c2w).T).float().to(dev)
    cam.full_projection = cam.world_to_camera.unsqueeze(0).bmm(cam.projection.unsqueeze(0)).squeeze(0)
    cam.camera_center = cam.world_to_camera.inverse()[3, :3]
    return cam

def to_u8(x): return (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

def normal_img(out):
    nk = next((k for k in ("rend_normal", "normal", "surf_normal") if k in out and torch.is_tensor(out[k])), None)
    if nk is None: return None
    nm = torch.nn.functional.normalize(out[nk], dim=0); al = out.get("rend_alpha", torch.ones_like(nm[:1])).clamp(0, 1)
    return to_u8((nm * 0.5 + 0.5) * al + (1 - al))      # 法向 [-1,1] -> 顏色，沒有東西的地方白底

def psnr_all(model, renderer, tag):
    ps = []
    with torch.no_grad():
        for i in range(len(names)):
            o = renderer(cams[i].to_device(dev), model, bg_color=bg)["render"].clamp(0, 1)
            ps.append(float(-10 * torch.log10(((o - gt_of(i, o)) ** 2).mean().clamp_min(1e-12))))
    with open(f"{a.out}/psnr_{tag}.csv", "w") as f:
        f.write("name,psnr\n"); f.writelines(f"{n},{p:.4f}\n" for n, p in zip(names, ps))
    print(f"[{tag}] 741 幀平均 PSNR {np.mean(ps):.3f}", flush=True); return np.array(ps)

def save_views(model, renderer, tag, sel):
    with torch.no_grad():
        for i in sel:
            o = renderer(cams[i].to_device(dev), model, bg_color=bg); n = names[i][:-4]
            Image.fromarray(to_u8(o["render"])).save(f"{a.out}/{n}_{tag}_rgb.jpg", quality=95)
            nm = normal_img(o)
            if nm is not None: Image.fromarray(nm).save(f"{a.out}/{n}_{tag}_nrm.jpg", quality=95)
            if tag == "ours": Image.fromarray(to_u8(gt_of(i, o["render"]))).save(f"{a.out}/{n}_gt.jpg", quality=95)
        for k, c2w in enumerate(coast):
            o = renderer(coast_cam(c2w), model, bg_color=bg); n = f"coast{k * a.coast_step:04d}"
            Image.fromarray(to_u8(o["render"])).save(f"{a.out}/{n}_{tag}_rgb.jpg", quality=95)
            nm = normal_img(o)
            if nm is not None: Image.fromarray(nm).save(f"{a.out}/{n}_{tag}_nrm.jpg", quality=95)
    print(f"[{tag}] 存了 {len(sel)} 個測試視角＋{len(coast)} 幀海岸", flush=True)

# 1) 逐幀 PSNR
m, r = load(a.ours); p_ours = psnr_all(m, r, "ours"); del m, r; gc.collect(); torch.cuda.empty_cache()
m, r = load(a.citygs); p_cg = psnr_all(m, r, "citygs")
gain = p_ours - p_cg; order = np.argsort(-gain)
med = np.argsort(np.abs(gain - np.median(gain)))
sel = list(dict.fromkeys([int(i) for i in order[:a.top]] + [int(i) for i in med[:a.mid]] + [names.index(v + ".png") for v in a.views if v + ".png" in names]))
print(f"贏幅：平均 {gain.mean():+.3f}、中位 {np.median(gain):+.3f}、我們贏的幀 {100 * (gain > 0).mean():.1f}%；候選 {len(sel)} 幀", flush=True)
# 2) 存圖（CityGS 已載入）
save_views(m, r, "citygs", sel); del m, r; gc.collect(); torch.cuda.empty_cache()
m, r = load(a.ours); save_views(m, r, "ours", sel); del m, r

# 3) 挑圖用的小圖：每列 GT | CityGS | 我們 | CityGS 法向 | 我們法向
rows = [(names[i][:-4], f"{names[i][:-4]}  CityGS {p_cg[i]:.2f} / ours {p_ours[i]:.2f} ({gain[i]:+.2f})") for i in sel] + \
       [(f"coast{k * a.coast_step:04d}", f"coast{k * a.coast_step:04d}") for k in range(len(coast))]
tw = 360
for s in range(0, len(rows), 8):
    chunk = rows[s:s + 8]; th = round(tw * 9 / 16); sheet = Image.new("RGB", (tw * 5 + 40, (th + 30) * len(chunk)), "white"); d = ImageDraw.Draw(sheet)
    for j, (n, lab) in enumerate(chunk):
        for c, suf in enumerate(("gt", "citygs_rgb", "ours_rgb", "citygs_nrm", "ours_nrm")):
            f = f"{a.out}/{n}_{suf}.jpg"
            if os.path.exists(f): sheet.paste(Image.open(f).resize((tw, th)), (c * (tw + 10), j * (th + 30) + 26))
        d.text((4, j * (th + 30) + 6), lab, fill=(0, 0, 0))
    sheet.save(f"{a.out}/sheet_{s // 8:02d}.jpg", quality=85)
print("ALL DONE", flush=True)
