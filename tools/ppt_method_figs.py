"""PPT 方法投影片（Slide 6～9）右側配圖（12-07 使用者「照需求幫我產圖」）。
每張是一張白色圓角卡片、透明背景（投影片底色是漸層），尺寸＝投影片座標 860x620 的 2 倍，放在投影片右半邊。
真實資料：深度圖（照片 1201）、SfM 點俯視＋各塊上限（configs/cap_alloc_sfm_g44.json x 平均 210 萬）、海面錨定層／海面消融圖。
示意圖（面內增生、精簡規則、逐貢獻深度上限、參數拆解、光柵器）只用線條＋深藍／橘，不放裝飾圖示。
用法：python tools/ppt_method_figs.py [--out 紀錄/海報圖/PPT方法圖]"""
import argparse, base64, io, json, math, os, subprocess, sys
import numpy as np
from PIL import Image

W, H = 860, 620
FONT = "Noto Sans CJK TC"
NAVY, TXT, SUB, ORG, LINE, PALE, OPALE, RED = "#1F4E79", "#1F3B57", "#4A6178", "#C2611F", "#C5D6E6", "#EEF3F8", "#FCEFE4", "#C0392B"
SRC = "紀錄/海報圖/素材"
CAP_AVG = 2.1   # 平均每塊上限（百萬）

class Fig:
    def __init__(self): self.o = []
    def add(self, s): self.o.append(s)
    def text(self, x, y, s, size=26, fill=TXT, weight=400, anchor="middle"):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>')
    def line(self, pts, color=NAVY, w=4, dash=None, cap="round"):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts); da = f'stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linecap="{cap}" stroke-linejoin="round" {da}/>')
    def arrow(self, p, q, color=NAVY, w=4, dash=None, head=16):
        self.line([p, q], color, w, dash)
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        p1 = (q[0] - head * math.cos(a - 0.45), q[1] - head * math.sin(a - 0.45)); p2 = (q[0] - head * math.cos(a + 0.45), q[1] - head * math.sin(a + 0.45))
        self.add(f'<path d="M{p1[0]:.1f},{p1[1]:.1f} L{q[0]:.1f},{q[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} z" fill="{color}"/>')
    def rect(self, x, y, w, h, fill=PALE, stroke=NAVY, sw=2.5, rx=10, op=1.0):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"/>')
    def disk(self, cx, cy, L, ang, color=ORG, w=9, op=1.0):   # 2D 高斯面元側看＝一條粗短線
        dx, dy = L / 2 * math.cos(ang), L / 2 * math.sin(ang)
        self.add(f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-opacity="{op}"/>')
    def img(self, x, y, w, h, im):
        a = w / h; tw = min(im.width, round(im.height * a)); th = min(im.height, round(im.width / a))
        l, t = (im.width - tw) // 2, (im.height - th) // 2; im = im.crop((l, t, l + tw, t + th)).convert("RGB")
        b = io.BytesIO(); im.save(b, "JPEG", quality=92)
        self.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" href="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}"/>')
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{LINE}" stroke-width="2"/>')
    def card(self, title):
        self.add(f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="20" fill="#FFFFFF" fill-opacity="0.95" stroke="{LINE}" stroke-width="2"/>')
        self.text(W / 2, 52, title, 32, NAVY, 700)
    def save(self, path):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">' + "".join(self.o) + "</svg>"
        open(path + ".svg", "w", encoding="utf-8").write(svg)
        subprocess.run(["rsvg-convert", "-z", "2", "-o", path + ".png", path + ".svg"], check=True); print("->", path + ".png")

def cmap(x):
    x = np.clip(x, 0, 1)[..., None]
    c0, c1, c2 = np.array([30, 60, 120]), np.array([60, 170, 190]), np.array([250, 225, 120])
    return np.where(x < 0.5, c0 + (c1 - c0) * (x / 0.5), c1 + (c2 - c1) * ((x - 0.5) / 0.5)).astype(np.uint8)

# ── Slide 6-1：SfM 校正深度 ──
def fig_depth(out):
    f = Fig(); f.card("SfM 局部校正單目深度")
    def depth_img(npy):
        d = np.load(npy).astype(np.float32); lo, hi = np.percentile(d, 2), np.percentile(d, 98)
        return Image.fromarray(cmap((d - lo) / max(hi - lo, 1e-9)))
    iw, ih = 330, 230
    f.img(50, 86, iw, ih, depth_img(f"{SRC}/mono_1201.npy")); f.text(50 + iw / 2, 86 + ih + 34, "單目深度（Depth Anything V2）", 22, SUB)
    f.img(W - 50 - iw, 86, iw, ih, Image.open(f"{SRC}/depth_tri.png")); f.text(W - 50 - iw / 2, 86 + ih + 34, "SfM 校正後", 22, ORG, 700)
    f.arrow((50 + iw + 14, 86 + ih / 2), (W - 50 - iw - 14, 86 + ih / 2), NAVY, 5)
    # 誤差中位（對 MatrixCity 真深度，350 張）
    y0 = 420; bx = 230; bw_max = 440; bh = 46
    for k, (lab, v, c) in enumerate((("單目", 2.15, NAVY), ("校正後", 0.15, ORG))):
        y = y0 + k * 70; w = bw_max * v / 2.15
        f.text(bx - 20, y + bh / 2 + 9, lab, 26, c, 700, "end"); f.rect(bx, y, max(w, 6), bh, fill=c, stroke=c, rx=8)
        f.text(bx + max(w, 6) + 14, y + bh / 2 + 10, f"{v:.2f}%", 28, c, 700, "start")
    f.text(W / 2, H - 22, "深度誤差中位數（對 MatrixCity 真深度，350 張；真深度只用來檢查）", 20, SUB)
    f.save(out)

# ── Slide 6-2：依 SfM 分配每塊上限 ──
def fig_budget(out):
    import torch
    sys.path.insert(0, ".")
    from internal.utils.colmap import read_points3D_binary
    from internal.utils.citygs_partitioning_utils import PartitionCoordinates
    D = "data/matrix_city/aerial/train/block_all"
    p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
    Rt = p["extra_data"]["rotation_transform"][:3, :3].double().numpy()
    pts = read_points3D_binary(f"{D}/sparse/0/points3D.bin")
    P = np.stack([q.xyz for q in pts.values()]); ok = np.array([len(q.image_ids) >= 3 and q.error < 1.5 for q in pts.values()])
    xy = (P[ok] @ Rt.T)[:, :2]
    pxy = p["partition_coordinates"]["xy"].double().numpy(); psz = p["scene_config"]["partition_size"].double().numpy()
    lo, hi = np.percentile(xy, 0.5, 0), np.percentile(xy, 99.5, 0)          # 外圈的塊延伸到無限遠 => 裁到 SfM 點的範圍
    mn = np.clip(pxy, lo, hi); mx = np.clip(pxy + psz, lo, hi)
    w = json.load(open("configs/cap_alloc_sfm_g44.json"))["weights"]; caps = {int(k): v * CAP_AVG for k, v in w.items()}
    f = Fig(); f.card("依 SfM 點數分配每塊上限（平均 210 萬）")
    ax, ay, aw, ah = 60, 80, 500, 500
    s = min(aw / (hi[0] - lo[0]), ah / (hi[1] - lo[1])); ox = ax + (aw - s * (hi[0] - lo[0])) / 2; oy = ay + (ah - s * (hi[1] - lo[1])) / 2
    T = lambda x, y: (ox + (x - lo[0]) * s, oy + (hi[1] - y) * s)
    cmin, cmax = min(caps.values()), max(caps.values())
    def col(v):   # 淺 -> 深橘
        t = (v - cmin) / (cmax - cmin); a = np.array([253, 236, 220]); b = np.array([194, 97, 31]); c = (a + (b - a) * t).astype(int); return f"rgb({c[0]},{c[1]},{c[2]})"
    for b in range(len(mn)):
        (x0, y1), (x1, y0) = T(mn[b, 0], mn[b, 1]), T(mx[b, 0], mx[b, 1])
        f.rect(x0, y0, x1 - x0, y1 - y0, fill=col(caps[b]), stroke="#FFFFFF", sw=3, rx=0, op=0.85)
    # SfM 點（抽樣、灰）
    sel = np.random.default_rng(0).choice(len(xy), min(len(xy), 6000), replace=False)
    dots = "".join(f'<circle cx="{T(*xy[k])[0]:.1f}" cy="{T(*xy[k])[1]:.1f}" r="1.3"/>' for k in sel if lo[0] <= xy[k, 0] <= hi[0] and lo[1] <= xy[k, 1] <= hi[1])
    f.add(f'<g fill="{NAVY}" fill-opacity="0.35">{dots}</g>')
    for b in range(len(mn)):
        cx, cy = T((mn[b, 0] + mx[b, 0]) / 2, (mn[b, 1] + mx[b, 1]) / 2)
        f.text(cx, cy + 10, f"{caps[b] * 100:.0f}萬", 25, TXT, 700)
    # 右側說明
    tx = 600
    f.text(tx, 200, "SfM 點越密", 26, TXT, 700, "start"); f.text(tx, 236, "=> 分到越多顆", 26, TXT, 700, "start")
    f.text(tx, 300, f"最多 {cmax * 100:.0f} 萬", 26, ORG, 700, "start"); f.text(tx, 336, f"最少 {cmin * 100:.0f} 萬", 26, SUB, 700, "start")
    f.text(tx, 420, "不用先訓練", 26, TXT, 700, "start"); f.text(tx, 456, "全場景粗模型", 26, TXT, 700, "start"); f.text(tx, 492, "（省約 3.5 小時）", 24, SUB, 400, "start")
    f.save(out)

# ── Slide 7-1：面內增生 vs 一般增生 ──
def fig_inplane(out):
    f = Fig(); f.card("新點長在母面元的平面內")
    rng = np.random.default_rng(3)
    for k, (title, inplane) in enumerate((("一般增生（3DGS-MCMC）", False), ("面內增生（本研究）", True))):
        x0 = 40 + k * 410; cx = x0 + 190; gy = 330
        f.rect(x0, 90, 380, 430, fill=PALE if not inplane else OPALE, stroke=NAVY if not inplane else ORG, sw=2.5, rx=14)
        f.line([(x0 + 20, gy), (x0 + 360, gy)], SUB, 3)                       # 真實表面（側看）
        f.text(x0 + 355, gy + 32, "表面", 20, SUB, 400, "end")
        f.disk(cx, gy, 90, 0, NAVY, 11)                                        # 母面元
        f.text(cx, gy - (24 if inplane else 28), "母面元", 20, NAVY, 700)
        for j in range(6):
            if inplane:
                ox = (j - 2.5) * 52 + rng.normal(0, 4); f.disk(cx + ox, gy + 3 * (1 if j % 2 else -1), 46, 0, ORG, 9)
            else:
                ox, oy = [(-120, -80), (95, -60), (-60, 75), (130, 55), (-140, 20), (40, 110)][j]; f.disk(cx + ox, gy + oy, 46, [0.6, -0.9, 1.1, -0.4, 0.9, -1.2][j], ORG, 9, 0.9)
        f.text(cx, 140, title, 25, ORG if inplane else TXT, 700)
        f.text(cx, 485, "新點貼在表面上" if inplane else "新點散到表面上下", 22, ORG if inplane else SUB, 700 if inplane else 400)
    f.text(W / 2, H - 24, "側看：粗短線＝2D 高斯面元（扁平圓盤）", 20, SUB)
    f.save(out)

# ── Slide 7-2：精簡規則 ──
def fig_prune(out):
    f = Fig(); f.card("刪掉冗餘、看不到、太透明的面元")
    rules = [("合併相近的高斯", "共面又同色的兩顆併成一顆"), ("刪掉透明的高斯", "不透明度太低的直接刪"),
             ("依貢獻剪枝", "蓋很大卻貢獻很少的先剪"), ("刪掉沒被看到的", "整個視角窗口都沒被看到")]
    for k, (t, d) in enumerate(rules):
        y = 95 + k * 120; x = 40
        f.rect(x, y, 780, 104, fill=OPALE, stroke=ORG, sw=2.5, rx=14)
        # 左邊小示意：前 -> 後
        lx = x + 30; cy = y + 52
        if k == 0:
            f.disk(lx + 30, cy - 6, 60, 0, ORG, 9); f.disk(lx + 48, cy + 6, 60, 0, ORG, 9, 0.8); f.arrow((lx + 100, cy), (lx + 140, cy), NAVY, 3, head=12); f.disk(lx + 185, cy, 76, 0, ORG, 10)
        elif k == 1:
            f.disk(lx + 40, cy, 60, 0, ORG, 9, 0.25); f.arrow((lx + 100, cy), (lx + 140, cy), NAVY, 3, head=12); f.text(lx + 185, cy + 12, "刪除", 24, RED, 700)
        elif k == 2:
            f.disk(lx + 40, cy, 110, 0, ORG, 6, 0.45); f.arrow((lx + 110, cy), (lx + 150, cy), NAVY, 3, head=12); f.text(lx + 192, cy + 12, "剪掉", 24, RED, 700)
        else:
            f.line([(lx, cy - 34), (lx + 70, cy), (lx, cy + 34)], SUB, 3); f.disk(lx + 30, cy + 38, 40, 0, ORG, 9, 0.9)
            f.arrow((lx + 100, cy), (lx + 140, cy), NAVY, 3, head=12); f.text(lx + 185, cy + 12, "刪除", 24, RED, 700)
        f.text(x + 270, y + 46, t, 28, ORG, 700, "start"); f.text(x + 270, y + 82, d, 22, SUB, 400, "start")
    f.save(out)

# ── Slide 8-1：逐貢獻深度上限 ──
def fig_depthcap(out):
    f = Fig(); f.card("逐貢獻深度上限：只罰躲在表面後方的高斯")
    cam = (110, 150); surf_y = 400
    f.add(f'<path d="M{cam[0] - 34},{cam[1] - 22} h52 v44 h-52 z" fill="{NAVY}"/>'); f.text(cam[0] - 8, cam[1] - 34, "相機", 22, NAVY, 700)
    end = (720, 560)
    f.line([cam, end], SUB, 3, "10,8")
    f.add(f'<rect x="40" y="{surf_y}" width="{W - 80}" height="140" fill="{PALE}"/>'); f.line([(40, surf_y), (W - 40, surf_y)], NAVY, 5)
    f.text(W - 50, surf_y - 14, "校正深度的表面（地面、屋頂）", 22, NAVY, 700, "end")
    def on_ray(t): return (cam[0] + (end[0] - cam[0]) * t, cam[1] + (end[1] - cam[1]) * t)
    ts = [0.42, 0.55, 0.66, 0.78, 0.9]
    t_s = (surf_y - cam[1]) / (end[1] - cam[1])
    for t in ts:
        x, y = on_ray(t); front = t < t_s
        f.disk(x, y, 54, -0.15, NAVY if front else ORG, 10)
        if not front:
            f.line([(x - 14, y - 14), (x + 14, y + 14)], RED, 5); f.line([(x - 14, y + 14), (x + 14, y - 14)], RED, 5)
    x, y = on_ray(0.55); f.arrow((x + 150, y - 110), (x + 34, y - 16), ORG, 4, head=16)
    f.text(x + 155, y - 118, "梯度只給前面的", 24, ORG, 700, "start")
    xb, yb = on_ray(0.84); f.text(xb + 40, yb + 6, "後方的貢獻被懲罰", 24, RED, 700, "start")
    f.text(W / 2, 112, "逐顆檢查，不是只看整條光線的平均深度", 22, SUB)
    f.save(out)

# ── Slide 8-2：海面錨定層＋消融 ──
def fig_sea(out):
    f = Fig(); f.card("海面錨定層＋浮塊收回")
    f.img(40, 80, 380, 250, Image.open(f"{SRC}/sea_layer.png")); f.text(230, 362, "每格一顆，固定在海面上", 22, ORG, 700)
    abl = Image.open(f"{SRC}/lab_seaabl_b1.png").convert("RGB"); tw, th = 1600, 900; rh = abl.height / 3
    y0 = round(rh + (rh - th)); nosea = abl.crop((tw, y0, 2 * tw, y0 + th)); full = abl.crop((0, y0, tw, y0 + th))
    f.img(440, 80, 380, 250, nosea); f.text(630, 362, "拿掉海面機制：浮塊擋住城市", 22, TXT, 700)
    f.img(240, 390, 380, 190, full); f.text(430, 606, "完整方法：同一視角，海面乾淨", 22, ORG, 700)
    f.save(out)

# ── Slide 9-1：每顆參數 58 -> 20 ──
def fig_params(out):
    f = Fig(); f.card("每顆高斯的參數：58 → 20 個")
    x0, scale, bh = 150, 10.5, 70
    rows = [("原本", [("幾何 10", 10, NAVY), ("顏色（SH 3 階 × RGB）48", 48, "#9DB4CC")]),
            ("我們", [("幾何 10", 10, NAVY), ("底色 3", 3, ORG), ("視角項 7", 7, "#E8A06A")])]
    for k, (lab, segs) in enumerate(rows):
        y = 140 + k * 170; x = x0
        f.text(x0 - 20, y + bh / 2 + 10, lab, 30, ORG if k else TXT, 700, "end")
        for t, n, c in segs:
            w = n * scale; f.rect(x, y, w, bh, fill=c, stroke="#FFFFFF", sw=2, rx=6)
            if w > 70: f.text(x + w / 2, y + bh / 2 + 9, t if w > 180 else t.split(" ")[0], 22, "#FFFFFF", 700)
            else: f.text(x + w / 2, y + bh + 30, t, 20, c, 700)
            x += w
        f.text(x + 16, y + bh / 2 + 11, f"{sum(n for _, n, _ in segs)}", 32, ORG if k else TXT, 700, "start")
    f.text(W / 2, 470, "只學看得到的 8 維；視角項三色共用（只隨視角調明暗）", 24, TXT, 700)
    f.text(W / 2, 512, "幾何 10＝位置 3＋旋轉 4＋尺度 2＋不透明度 1", 21, SUB)
    f.save(out)

# ── Slide 9-2：光柵器：提前終止＋反向跳過 ──
def fig_raster(out):
    f = Fig(); f.card("一條光線上的混合：前向提前終止、反向跳過小貢獻")
    # 依前後順序排好的高斯：權重 w＝T·α（長條高度）
    ws = [0.55, 0.30, 0.10, 0.035, 0.0125, 0.0016, 0.0008, 0.0004]   # 前 6 顆合計 0.9991 => 剩 0.0009 < 0.001 => 混完第 6 顆就停
    x0, base, bw, gap, sc = 90, 430, 62, 22, 480
    stop = 5   # T < 1e-3 之後那一顆混完就停（示意）
    for i, w in enumerate(ws):
        x = x0 + i * (bw + gap); h = max(w * sc, 6)
        skipped = w < 0.002; after = i > stop
        col = "#D5DCE4" if after else (OPALE if skipped else ORG)
        stc = "#B0B8C2" if after else (ORG if skipped else ORG)
        f.rect(x, base - h, bw, h, fill=col, stroke=stc, sw=2.5, rx=6)
        f.text(x + bw / 2, base + 32, f"{i + 1}", 22, SUB)
    f.line([(60, base), (W - 50, base)], SUB, 3)
    f.text(W / 2, base + 66, "由前到後的高斯（長條高度＝這一顆對像素的貢獻 T·α）", 21, SUB)
    xs = x0 + (stop + 1) * (bw + gap) - gap / 2
    f.line([(xs, 110), (xs, base + 6)], NAVY, 4, "10,7"); f.text(xs + 12, 135, "前向：剩下的穿透率", 22, NAVY, 700, "start"); f.text(xs + 12, 165, "< 0.001 => 停", 22, NAVY, 700, "start")
    xk = x0 + 5 * (bw + gap) + bw / 2; f.arrow((xk - 130, 250), (xk - 6, base - 20), ORG, 4, head=16)
    f.text(xk - 140, 240, "反向：貢獻 < 0.002 不回傳梯度", 22, ORG, 700, "end")
    f.text(xk - 140, 272, "（畫面完全不變）", 20, SUB, 400, "end")
    f.save(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/PPT方法圖"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_depth(f"{a.out}/S6_1_深度校正"); fig_budget(f"{a.out}/S6_2_分塊上限")
    fig_inplane(f"{a.out}/S7_1_面內增生"); fig_prune(f"{a.out}/S7_2_精簡規則")
    fig_depthcap(f"{a.out}/S8_1_逐貢獻深度上限"); fig_sea(f"{a.out}/S8_2_海面錨定")
    fig_params(f"{a.out}/S9_1_參數拆解"); fig_raster(f"{a.out}/S9_2_光柵器")

if __name__ == "__main__":
    main()
