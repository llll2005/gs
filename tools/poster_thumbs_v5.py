"""12-06 海報流程圖 v5 用的真實小圖（教授：圖太 AI、字太小太雜 => 每格放我們真實的資料／結果）。
輸出到 紀錄/海報圖/素材/：
  input_sfm.png   空拍照片＋SfM 點（投影到這張照片）
  depth_mono.png  單目深度（Depth Anything V2）   depth_tri.png  SfM 校正後的深度
  mask.png        塊外遮罩三區疊在照片上           init.png       稠密表面起點（投影到這張照片）
  blocks.png      全場景 SfM 點俯視、依 4x4 分塊上色
  lowres.png      先低解析度、後全解析度（同一張算繪，0.35／0.5／0.75／1 倍）
  sea_citygs.png／sea_ours.png  海岸低空飛行同一幀：CityGaussianV2／我們（11-25 影片）
  render.png      我們的新視角算繪
用法：python tools/poster_thumbs_v5.py（本機 CPU；影片幀要先有 outputs/lab/videos_1125/*_coast.mp4）"""
import os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, ".")
from internal.utils.colmap import read_points3D_binary, read_images_binary, read_cameras_binary, qvec2rotmat

D = "data/matrix_city/aerial/train/block_all"; O = "紀錄/海報圖/素材"; os.makedirs(O, exist_ok=True)
NAME = "1201.png"; BLK = 1; TW = 960      # 1201：高樓（深度看得出結構）、遮罩三區都有（A 57%、B 31%、C 12%）          # 小圖寬（像素）

def save(im, n):
    w = TW if im.width > TW else im.width
    im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).save(f"{O}/{n}"); print("->", n)

def cmap(x):   # 簡單的藍-青-黃色階（不用 matplotlib）
    x = np.clip(x, 0, 1)[..., None]
    c0, c1, c2 = np.array([30, 60, 120]), np.array([60, 170, 190]), np.array([250, 225, 120])
    return np.where(x < 0.5, c0 + (c1 - c0) * (x / 0.5), c1 + (c2 - c1) * ((x - 0.5) / 0.5)).astype(np.uint8)

photo = Image.open(f"{D}/input/{NAME}").convert("RGB")
cams = read_cameras_binary(f"{D}/sparse/0/cameras.bin"); ims = read_images_binary(f"{D}/sparse/0/images.bin")
im = next(v for v in ims.values() if v.name == NAME); cam = cams[im.camera_id]
R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec); fx, fy, cx, cy = (cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], cam.params[1], cam.params[2]))
sx, sy = photo.width / cam.width, photo.height / cam.height
def proj(X):
    Xc = X @ R.T + t; z = Xc[:, 2]; ok = z > 0
    u = (fx * Xc[:, 0] / z + cx) * sx; v = (fy * Xc[:, 1] / z + cy) * sy
    ok &= (u >= 0) & (u < photo.width) & (v >= 0) & (v < photo.height)
    return u[ok], v[ok], z[ok], ok

# 1 照片＋SfM 點
pts = read_points3D_binary(f"{D}/sparse/0/points3D.bin")
P = np.stack([q.xyz for q in pts.values()]); ok3 = np.array([len(q.image_ids) >= 3 and q.error < 1.5 for q in pts.values()])
u, v, z, _ = proj(P[ok3])
a = photo.copy(); dr = ImageDraw.Draw(a)
_k = np.random.default_rng(1).choice(len(u), min(len(u), 4000), replace=False)   # 抽 4000 點，照片要看得到
for x, y in zip(u[_k], v[_k]): dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 140, 40), outline=(120, 50, 0))
save(a, "input_sfm.png"); print("  SfM 點在畫面內：", len(u))

# 2 單目深度 vs 校正深度（逆深度，越亮越近）
for f, n in ((f"{O}/mono_{NAME[:-4]}.npy", "depth_mono.png"), (f"{D}/estimated_depths_tri/{NAME}.npy", "depth_tri.png")):   # 單目深度本機沒有 => 從 lab 複製（logs/poster_mono_<名>.npy）
    if not os.path.exists(f): print("  ⚠ 缺", f); continue
    d = np.load(f).astype(np.float32); lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    save(Image.fromarray(cmap((d - lo) / max(hi - lo, 1e-9))), n)

# 3 塊外遮罩（A 計分＝原色、B 要透明＝橘、C 不計分＝灰）
mf = f"{D}/block_masks44_tri/block_{BLK}/{NAME}"
if os.path.exists(mf):
    m = np.asarray(Image.open(mf).convert("L").resize(photo.size, Image.NEAREST)); vals = sorted(set(np.unique(m).tolist())); print("  遮罩值：", vals)
    base = np.asarray(photo).astype(np.float32); out = base.copy()
    # 依值由小到大當 A／B／C（block_mask44 慣例：0＝A 本塊、中間值＝B、最大＝C）；只有兩個值時當 A／C
    A, B, C = 1, 2, 0     # tools/block_mask44.py：1＝A 塊內（計分）、2＝B 塊外且空（要透明）、0＝C 不計分
    if B is not None: out[m == B] = base[m == B] * 0.45 + np.array([232, 131, 58]) * 0.55
    g = base[m == C].mean(axis=1, keepdims=True); out[m == C] = g * 0.5 + 40
    save(Image.fromarray(out.clip(0, 255).astype(np.uint8)), "mask.png")
else:
    print("  ⚠ 缺遮罩", mf)

# 4 稠密表面起點（投影；依深度上色）
pf = f"{D}/sfmfill_tri44_crop/dup1/block_{BLK}.ply"
if os.path.exists(pf):
    from plyfile import PlyData
    v_ = PlyData.read(pf)["vertex"]; X = np.stack([v_["x"], v_["y"], v_["z"]], 1).astype(np.float64)
    rgb = np.stack([v_["red"], v_["green"], v_["blue"]], 1)
    u, vv, z, ok = proj(X); rgb = rgb[ok]
    canvas = np.full((photo.height, photo.width, 3), 28, np.uint8); zb = np.full((photo.height, photo.width), np.inf)
    o = np.argsort(-z)
    for k in o:
        x, y = int(u[k]), int(vv[k])
        for dx in (0, 1):
            for dy in (0, 1):
                if x + dx < photo.width and y + dy < photo.height: canvas[y + dy, x + dx] = rgb[k]
    save(Image.fromarray(canvas), "init.png"); print("  起點點數（畫面內）：", len(u))

# 5 全場景 SfM 點俯視、依 4x4 分塊上色
import torch
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
Rt = p["extra_data"]["rotation_transform"][:3, :3].double().numpy()
xy = (P[ok3] @ Rt.T)[:, :2]; lo, hi = np.percentile(xy, 1, 0), np.percentile(xy, 99, 0)
from internal.utils.citygs_partitioning_utils import PartitionCoordinates
pc = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
_bb = pc.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
bb = [np.stack([_bb.min[k].numpy(), _bb.max[k].numpy()]) for k in range(_bb.min.shape[0])]
Wp = 900; Hp = round(Wp * (hi[1] - lo[1]) / (hi[0] - lo[0]))
img = Image.new("RGB", (Wp, Hp), (250, 250, 250)); dr = ImageDraw.Draw(img)
pal = [(31, 78, 121), (46, 106, 158), (91, 164, 214), (143, 157, 174)]
def toP(q): return ((q[..., 0] - lo[0]) / (hi[0] - lo[0]) * (Wp - 1), (1 - (q[..., 1] - lo[1]) / (hi[1] - lo[1])) * (Hp - 1))
bid = np.full(len(xy), -1)
for b in range(len(bb)):
    mn, mx = np.asarray(bb[b]).reshape(2, 2).min(0), np.asarray(bb[b]).reshape(2, 2).max(0)
    inb = (xy[:, 0] >= mn[0]) & (xy[:, 0] < mx[0]) & (xy[:, 1] >= mn[1]) & (xy[:, 1] < mx[1]); bid[inb & (bid < 0)] = b
X_, Y_ = toP(xy)
sel = np.random.default_rng(0).choice(len(xy), min(len(xy), 400000), replace=False)
for k in sel:
    c = pal[(bid[k] + (bid[k] // 4)) % 4] if bid[k] >= 0 else (200, 200, 200); dr.point((X_[k], Y_[k]), fill=c)
for b in range(len(bb)):
    mn, mx = np.asarray(bb[b]).reshape(2, 2).min(0), np.asarray(bb[b]).reshape(2, 2).max(0)
    (x0, y1), (x1, y0) = toP(np.array([mn[0], mn[1]])), toP(np.array([mx[0], mx[1]]))
    dr.rectangle((x0, y0, x1, y1), outline=(232, 131, 58) if b == BLK else (255, 255, 255), width=5 if b == BLK else 3)
save(img, "blocks.png")

# 6 先低解析度、後全解析度（我們的算繪 0711，四段）
r = Image.open("outputs/site/img/0711_ours.webp").convert("RGB").crop((300, 150, 1100, 600))
tiles = []
for s in (0.35, 0.5, 0.75, 1.0):
    q = r.resize((round(r.width * s), round(r.height * s)), Image.BILINEAR).resize(r.size, Image.NEAREST); tiles.append(q)
strip = Image.new("RGB", (r.width * 4 + 30, r.height), "white")
for k, q in enumerate(tiles): strip.paste(q, (k * (r.width + 10), 0))
save(strip, "lowres.png")

# 7 海岸同一幀：CityGaussianV2／我們（16 s）
for m, n in (("citygs", "sea_citygs.png"), ("ours", "sea_ours.png")):
    f = f"outputs/lab/videos_1125/{m}_coast.mp4"; tmp = f"/tmp/_coast_{m}.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "16", "-i", f, "-frames:v", "1", tmp], check=True)
    save(Image.open(tmp).convert("RGB").crop((0, 200, 1250, 900)), n)

# 7b 海面錨定層（lab 的海面版起點 sfmfill_tri44sea9nd_crop/dup1/block_1.ply 裡標成海面的那幾列，投影到第 1 塊的海港照片 0936）
if os.path.exists(f"{O}/sea9_block_1.ply"):
    from plyfile import PlyData
    v_ = PlyData.read(f"{O}/sea9_block_1.ply")["vertex"]; sm = np.load(f"{O}/sea9_block_1_sea.npy")
    Xs = np.stack([v_["x"], v_["y"], v_["z"]], 1).astype(np.float64)[sm]
    ph = Image.open(f"{D}/input/0936.png").convert("RGB")
    im2 = next(q for q in ims.values() if q.name == "0936.png"); R2 = qvec2rotmat(im2.qvec); t2 = np.asarray(im2.tvec)
    Xc = Xs @ R2.T + t2; z = Xc[:, 2]; ok = z > 0
    uu = (fx * Xc[ok, 0] / z[ok] + cx) * sx; vv = (fy * Xc[ok, 1] / z[ok] + cy) * sy
    ov = Image.new("RGBA", ph.size, (0, 0, 0, 0)); d2 = ImageDraw.Draw(ov)
    for x_, y_ in zip(uu, vv):
        if 0 <= x_ < ph.width and 0 <= y_ < ph.height: d2.ellipse((x_ - 5, y_ - 5, x_ + 5, y_ + 5), fill=(70, 160, 230, 150))
    save(Image.alpha_composite(ph.convert("RGBA"), ov).convert("RGB"), "sea_layer.png"); print("  海面錨定點（畫面內）：", int(((uu >= 0) & (uu < ph.width) & (vv >= 0) & (vv < ph.height)).sum()))

# 8 新視角算繪＋表面法向（lab：tools/probe/render_normal_1206.py 用最終模型 fs1207_final（12-07；之前是 fs1206_cl3）算繪測試視角 0466，下載成 lab_0466_*.png）
if os.path.exists(f"{O}/lab_0466_rgb.png"):
    save(Image.open(f"{O}/lab_0466_rgb.png").convert("RGB"), "render.png")
    _n = np.asarray(Image.open(f"{O}/lab_0466_rend_normal.png").convert("RGB")).astype(np.float32) / 127.5 - 1   # 法向（世界座標，0.5n+0.5）=> 灰階光影（像黏土模型）
    _l = np.array([0.35, -0.45, 0.82]); _l /= np.linalg.norm(_l)
    _sh = np.clip((_n * _l).sum(-1), 0, 1); _bg = (np.abs(_n).sum(-1) > 2.9)   # 背景＝(1,1,1) 白
    _g = (40 + 205 * _sh); _g[_bg] = 250
    save(Image.fromarray(np.stack([_g * 0.98, _g * 0.99, _g], -1).clip(0, 255).astype(np.uint8)), "normal.png")
else:
    save(Image.open("outputs/site/img/0466_ours.webp").convert("RGB"), "render.png")
