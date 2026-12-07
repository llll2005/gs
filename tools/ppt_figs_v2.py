"""PPT 圖第二版（12-07 使用者第二輪：圖要配合範本後面的圖表風格、不要一大塊白；每頁圖整合成一張；方法（二）補畫沒畫到的機制；
方法（四）上面兩張合併；結果 C 改成像 A 的放大版型；時間加上資料準備、顯存兩邊都給範圍）。
風格：半透明白面板（範本圖表的霧面板）、深藍字、本研究＝橘、懲罰＝紅；透明背景 PNG（2 倍像素）。
左欄方法圖＝600x1110（投影片左欄約 420x780 的比例）；圖表卡＝700x500。
資料：同 tools/ppt_method_figs.py／ppt_charts.py／ppt_results_figs.py 的來源（各函式註解）。
用法：python tools/ppt_figs_v2.py [--only M1 M2 ...] [--out 紀錄/海報圖/PPT圖_v2]"""
import argparse, base64, io, json, math, os, subprocess, sys
import numpy as np
from PIL import Image

FONT = "Noto Sans CJK TC"
NAVY, TXT, SUB, ORG, ORG2, RED, STEEL, GRID = "#173A5E", "#132F4C", "#3B5670", "#C2611F", "#E8A06A", "#B83227", "#7E9DB8", "#FFFFFF"
SRC = "紀錄/海報圖/素材"

class Fig:
    def __init__(self, w, h): self.W, self.H, self.o = w, h, []
    def add(self, s): self.o.append(s)
    def text(self, x, y, s, size=24, fill=TXT, weight=400, anchor="middle", op=1.0):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" fill-opacity="{op}" text-anchor="{anchor}">{s}</text>')
    def line(self, pts, color=NAVY, w=4, dash=None, op=1.0):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts); da = f'stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" stroke-opacity="{op}" stroke-linecap="round" stroke-linejoin="round" {da}/>')
    def arrow(self, p, q, color=NAVY, w=4, head=14, dash=None):
        self.line([p, q], color, w, dash); a = math.atan2(q[1] - p[1], q[0] - p[0])
        p1 = (q[0] - head * math.cos(a - 0.45), q[1] - head * math.sin(a - 0.45)); p2 = (q[0] - head * math.cos(a + 0.45), q[1] - head * math.sin(a + 0.45))
        self.add(f'<path d="M{p1[0]:.1f},{p1[1]:.1f} L{q[0]:.1f},{q[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} z" fill="{color}"/>')
    def rect(self, x, y, w, h, fill="#FFFFFF", op=0.5, stroke="none", sw=0, rx=8, sop=1.0, dash=None):
        da = f'stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}" stroke-opacity="{sop}" {da}/>')
    def circle(self, cx, cy, r, fill=NAVY, op=1.0, stroke="none", sw=0):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"/>')
    def disk(self, cx, cy, L, ang, color=ORG, w=9, op=1.0):      # 2D 高斯面元側看＝粗短線
        dx, dy = L / 2 * math.cos(ang), L / 2 * math.sin(ang)
        self.add(f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-opacity="{op}"/>')
    def img(self, x, y, w, h, im, border="#FFFFFF", bw=2, crop=True, fmt="JPEG"):
        if crop:
            a = w / h; tw = min(im.width, round(im.height * a)); th = min(im.height, round(im.width / a))
            l, t = (im.width - tw) // 2, (im.height - th) // 2; im = im.crop((l, t, l + tw, t + th))
        im = im.convert("RGBA" if fmt == "PNG" else "RGB")
        if im.width > 3 * w: im = im.resize((round(3 * w), round(3 * h)), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, fmt, **({"quality": 92} if fmt == "JPEG" else {}))
        mime = "jpeg" if fmt == "JPEG" else "png"
        self.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" href="data:image/{mime};base64,{base64.b64encode(b.getvalue()).decode()}"/>')
        if border: self.rect(x, y, w, h, fill="none", op=0, stroke=border, sw=bw, rx=0)
    def card(self, title=None, op=0.42):
        self.rect(0, 0, self.W, self.H, "#FFFFFF", op, rx=10)
        if title: self.text(self.W / 2, 50, title, 30, NAVY, 700)
    def section(self, y, s, size=25, x=26):
        self.rect(x, y - size + 2, 7, size + 2, NAVY, 1, rx=2); self.text(x + 18, y, s, size, NAVY, 700, "start")
    def save(self, path):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{self.H}" viewBox="0 0 {self.W} {self.H}">' + "".join(self.o) + "</svg>"
        open(path + ".svg", "w", encoding="utf-8").write(svg)
        subprocess.run(["rsvg-convert", "-z", "2", "-o", path + ".png", path + ".svg"], check=True); os.remove(path + ".svg"); print("->", path + ".png")

def depth_cmap(x):
    x = np.clip(x, 0, 1)[..., None]
    c0, c1, c2 = np.array([30, 60, 120]), np.array([60, 170, 190]), np.array([250, 225, 120])
    return np.where(x < 0.5, c0 + (c1 - c0) * (x / 0.5), c1 + (c2 - c1) * ((x - 0.5) / 0.5)).astype(np.uint8)

# ═════════ 方法（一）：校正深度＋塊外遮罩三區＋分配上限 ═════════
MASK_VIEW = ("1", "1647")   # 第 1 塊的訓練影像；三區都有（鄰塊高樓擋住本塊街道＝C）
def M1(out, cap_avg=2.1):
    f = Fig(600, 1110); f.card("前處理：不訓練粗模型")
    D = "data/matrix_city/aerial/train/block_all"
    f.section(100, "SfM 點局部校正單目深度")
    d = np.load(f"{SRC}/mono_1201.npy").astype(np.float32); lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    iw, ih = 262, 150
    f.img(26, 116, iw, ih, Image.fromarray(depth_cmap((d - lo) / max(hi - lo, 1e-9)))); f.text(26 + iw / 2, 116 + ih + 28, "單目深度", 22, SUB, 700)
    f.img(600 - 26 - iw, 116, iw, ih, Image.open(f"{SRC}/depth_tri.png")); f.text(600 - 26 - iw / 2, 116 + ih + 28, "SfM 校正後", 22, ORG, 700)
    f.text(40, 336, "誤差中位", 20, SUB, 400, "start")
    for k, (lab, v, c) in enumerate((("單目", 2.15, NAVY), ("校正後", 0.15, ORG))):
        y = 318 + k * 40; w = 300 * v / 2.15
        f.text(210, y + 24, lab, 21, c, 700, "end"); f.rect(222, y, max(w, 7), 30, c, 1, rx=5); f.text(222 + max(w, 7) + 10, y + 24, f"{v:.2f}%", 22, c, 700, "start")
    # ── 塊外遮罩三區（真實訓練影像）──
    f.section(436, "塊外遮罩：每張訓練影像分三區")
    blk, nm = MASK_VIEW
    g = Image.open(f"{D}/input/{nm}.png").convert("RGB").resize((960, 540)); m = np.array(Image.open(f"{D}/block_masks44_tri/block_{blk}/{nm}.png").resize((960, 540), Image.NEAREST))
    im = np.asarray(g).astype(np.float32)
    for v, c in ((2, np.array([60, 140, 230])), (0, np.array([150, 150, 150]))):
        k = m == v; im[k] = im[k] * 0.45 + c * 0.55
    f.img(16, 454, 352, 198, Image.fromarray(im.clip(0, 255).astype(np.uint8)), crop=False)
    for k, (c, op, t1, t2) in enumerate((("#FFFFFF", 0.9, "A 塊內", "照常計分"), ("#3C8CE6", 0.9, "B 塊外、空的", "要求透明"), ("#969696", 0.9, "C 被擋住、交界帶", "不計分"))):
        y = 470 + k * 64
        f.rect(382, y, 24, 24, c, op, NAVY if k == 0 else "none", 1.5 if k == 0 else 0, rx=4)
        f.text(414, y + 20, t1, 20, TXT, 700, "start"); f.text(414, y + 46, t2, 19, ORG if k == 1 else SUB, 700 if k == 1 else 400, "start")
    # ── 分配上限 ──
    import torch
    sys.path.insert(0, ".")
    from internal.utils.colmap import read_points3D_binary
    p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
    Rt = p["extra_data"]["rotation_transform"][:3, :3].double().numpy()
    pts = read_points3D_binary(f"{D}/sparse/0/points3D.bin")
    P = np.stack([q.xyz for q in pts.values()]); ok = np.array([len(q.image_ids) >= 3 and q.error < 1.5 for q in pts.values()])
    xy = (P[ok] @ Rt.T)[:, :2]
    pxy = p["partition_coordinates"]["xy"].double().numpy(); psz = p["scene_config"]["partition_size"].double().numpy()
    lo2, hi2 = np.percentile(xy, 0.5, 0), np.percentile(xy, 99.5, 0); mn = np.clip(pxy, lo2, hi2); mx = np.clip(pxy + psz, lo2, hi2)
    w = json.load(open("configs/cap_alloc_sfm_g44.json"))["weights"]; caps = {int(k): v * cap_avg for k, v in w.items()}
    f.section(712, "依 SfM 點數分配每塊上限")
    ax, ay, aw, ah = 26, 726, 330, 330
    s_ = min(aw / (hi2[0] - lo2[0]), ah / (hi2[1] - lo2[1])); ox = ax + (aw - s_ * (hi2[0] - lo2[0])) / 2; oy = ay
    T = lambda x, y: (ox + (x - lo2[0]) * s_, oy + (hi2[1] - y) * s_)
    cmin, cmax = min(caps.values()), max(caps.values())
    def col(v):
        t = (v - cmin) / (cmax - cmin); a_ = np.array([253, 236, 220]); b_ = np.array([194, 97, 31]); c = (a_ + (b_ - a_) * t).astype(int); return f"rgb({c[0]},{c[1]},{c[2]})"
    for b in range(len(mn)):
        (x0, y1), (x1, y0) = T(mn[b, 0], mn[b, 1]), T(mx[b, 0], mx[b, 1]); f.rect(x0, y0, x1 - x0, y1 - y0, col(caps[b]), 0.9, "#FFFFFF", 3, rx=0)
    sel = np.random.default_rng(0).choice(len(xy), min(len(xy), 4000), replace=False)
    f.add(f'<g fill="{NAVY}" fill-opacity="0.35">' + "".join(f'<circle cx="{T(*xy[k])[0]:.1f}" cy="{T(*xy[k])[1]:.1f}" r="1.1"/>' for k in sel if lo2[0] <= xy[k, 0] <= hi2[0] and lo2[1] <= xy[k, 1] <= hi2[1]) + "</g>")
    for b in range(len(mn)):
        cx, cy = T((mn[b, 0] + mx[b, 0]) / 2, (mn[b, 1] + mx[b, 1]) / 2); f.text(cx, cy + 8, f"{caps[b] * 100:.0f}萬", 20, TXT, 700)
    tx = 380
    f.text(tx, 790, "點越密、分越多", 22, TXT, 700, "start")
    f.text(tx, 846, "平均", 21, SUB, 400, "start"); f.text(tx + 50, 846, f"{cap_avg * 100:.0f} 萬", 24, ORG, 700, "start")
    f.text(tx, 890, f"範圍 {cmin * 100:.0f}～{cmax * 100:.0f} 萬", 21, SUB, 400, "start")
    f.text(tx, 960, "不用先訓練", 22, ORG, 700, "start"); f.text(tx, 990, "全場景粗模型", 22, ORG, 700, "start"); f.text(tx, 1020, "（省約 3.5 小時）", 20, ORG, 400, "start")
    f.save(out)

# ═════════ 方法（二）：增生（誤差導引＋面內）與精簡（五條規則） ═════════
def M2(out):
    f = Fig(600, 1110); f.card("增生與精簡（2D-MCMC）")
    f.section(108, "往誤差大的地方長、長在面內")
    rng = np.random.default_rng(3)
    for k, ours in enumerate((False, True)):
        x0 = 26 + k * 284; cx = x0 + 137; gy = 262; bw = 264
        f.rect(x0, 128, bw, 286, ORG if ours else "#FFFFFF", 0.13 if ours else 0.45, ORG if ours else "none", 2 if ours else 0, rx=12)
        f.text(cx, 164, "本研究" if ours else "一般增生（MCMC）", 23, ORG if ours else TXT, 700)
        f.line([(x0 + 14, gy), (x0 + bw - 14, gy)], SUB, 3)
        if not ours:
            f.disk(cx, gy, 70, 0, NAVY, 10)
            for (ox, oy, a) in [(-90, -60, 0.6), (70, -48, -0.9), (-50, 62, 1.1), (88, 50, -0.4), (-100, 18, 0.9), (30, 88, -1.2)]:
                f.disk(cx + ox, gy + oy, 38, a, ORG, 8, 0.9)
            f.text(cx, 392, "新點散到表面上下", 21, SUB)
        else:
            # 三個母面元：|g| 小／中／大 => 子點 0／1／3 個，都在面內
            for j, (px, g, n) in enumerate(((x0 + 40, "小", 0), (x0 + 118, "中", 1), (x0 + 206, "大", 3))):
                f.disk(px, gy, 40, 0, NAVY, 10)
                f.text(px, gy + 46, f"|g| {g}", 19, NAVY if g != "大" else RED, 700)
                for q in range(n):
                    f.disk(px + (q - (n - 1) / 2) * 30, gy - 14 - (q % 2) * 0, 26, 0, ORG, 8)
                if n: f.arrow((px, gy - 66), (px, gy - 24), ORG, 3, 10)
            f.text(cx, 392, "誤差大處多長、貼著表面", 20, ORG, 700)
    f.text(300, 448, "抽中機率 ∝ 不透明度 ×（1 ＋ |g| ÷ 平均 |g|）", 21, SUB)
    f.section(512, "精簡：五條規則")
    rules = [("合併相近的", "共面又同色的兩顆併成一顆", "merge"), ("刪掉透明的", "不透明度太低的直接刪", "trans"),
             ("依貢獻剪枝", "蓋很大、貢獻很少的先剪（V/C）", "vc"), ("刪掉沒被看到的", "整個視角窗口都沒被看到", "unseen"),
             ("最小 1 像素", "縮成小於 1 像素的拉回 1 像素", "px")]
    for k, (t, d_, kind) in enumerate(rules):
        y = 534 + k * 112; x = 26
        f.rect(x, y, 548, 100, "#FFFFFF", 0.45, rx=12)
        lx = x + 22; cy = y + 50
        if kind == "merge":
            f.disk(lx + 22, cy - 6, 44, 0, ORG, 8); f.disk(lx + 36, cy + 6, 44, 0, ORG, 8, 0.8); f.arrow((lx + 70, cy), (lx + 96, cy), NAVY, 3, 10); f.disk(lx + 128, cy, 56, 0, ORG, 9)
        elif kind == "trans":
            f.disk(lx + 30, cy, 48, 0, ORG, 8, 0.25); f.arrow((lx + 70, cy), (lx + 96, cy), NAVY, 3, 10); f.text(lx + 128, cy + 9, "刪", 24, RED, 700)
        elif kind == "vc":
            f.disk(lx + 34, cy, 78, 0, ORG, 5, 0.45); f.arrow((lx + 80, cy), (lx + 104, cy), NAVY, 3, 10); f.text(lx + 132, cy + 9, "剪", 24, RED, 700)
        elif kind == "unseen":
            f.line([(lx, cy - 26), (lx + 50, cy), (lx, cy + 26)], SUB, 3); f.disk(lx + 20, cy + 32, 28, 0, ORG, 8, 0.9)
            f.arrow((lx + 70, cy), (lx + 96, cy), NAVY, 3, 10); f.text(lx + 128, cy + 9, "刪", 24, RED, 700)
        else:
            f.circle(lx + 26, cy, 3, ORG); f.arrow((lx + 46, cy), (lx + 80, cy), NAVY, 3, 10)
            f.rect(lx + 96, cy - 13, 26, 26, "none", 0, NAVY, 2, rx=2, dash="4,3"); f.circle(lx + 109, cy, 12, ORG, 0.9)
        f.text(x + 182, y + 44, t, 26, ORG, 700, "start"); f.text(x + 182, y + 78, d_, 20, SUB, 400, "start")
    f.save(out)

# ═════════ 方法（四）：參數與記憶體＋二元熵＋光柵器 ═════════
# 不透明度分布（lab，b1 全部顆粒）：有二元熵＝fs1130_nol2（17k、平均 150 萬）；拿掉＝st1130_noent（同期消融；另差 L2、白色 SH、齊次規約三項顏色／等價設定）
OPA = {"拿掉二元熵": (0.0539, 0.4037, 0.5424), "有二元熵": (0.0182, 0.0430, 0.9388)}   # (< 0.05, 中間, > 0.95)
def M4(out):
    f = Fig(600, 1110); f.card("顏色壓縮、二元熵與光柵器")
    f.section(100, "每顆高斯：參數與記憶體")
    x0, sc, bh = 112, 6.6, 44
    rows = [("原本", [("幾何 10", 10, NAVY), ("顏色 48（SH 3 階 × RGB）", 48, STEEL)], "58 個"),
            ("我們", [("幾何 10", 10, NAVY), ("底色 3", 3, ORG), ("視角 7", 7, ORG2)], "20 個")]
    for k, (lab, segs, tot) in enumerate(rows):
        y = 120 + k * 64; x = x0
        f.text(x0 - 16, y + bh / 2 + 9, lab, 24, ORG if k else TXT, 700, "end")
        for t, n, c in segs:
            w = n * sc; f.rect(x, y, w, bh, c, 1, "#FFFFFF", 2, rx=5)
            if w > 120: f.text(x + w / 2, y + bh / 2 + 8, t, 19, "#FFFFFF", 700)
            elif w > 60: f.text(x + w / 2, y + bh / 2 + 8, t.split(" ")[0], 18, "#FFFFFF", 700)
            x += w
        f.text(x + 12, y + bh / 2 + 9, tot, 24, ORG if k else TXT, 700, "start")
    f.text(x0 + 4, 256, "底色 3＋視角 7（三色共用，只調明暗）", 19, ORG, 700, "start")
    f.text(x0 - 16, 296, "訓練記憶體（參數＋梯度＋Adam）", 19, SUB, 400, "start")
    for k, (lab, v, c, t) in enumerate((("原本", 928, STEEL, "928 B"), ("我們", 320, ORG, "320 B（少約三分之二）"))):
        y = 310 + k * 48; w = 300 * v / 928
        f.text(x0 - 16, y + 27, lab, 24, ORG if k else TXT, 700, "end"); f.rect(x0, y, w, 36, c, 1, rx=5)
        f.text(x0 + w + 12, y + 28, t, 22, c if k else TXT, 700, "start")
    # ── 二元熵 ──
    f.section(450, "二元熵：不透明度推向 0 或 1")
    cols = [("透明 < 0.05", "#D7E0E8", TXT), ("中間", ORG2, TXT), ("不透明 > 0.95", NAVY, "#FFFFFF")]
    for k, (lab, vals) in enumerate(OPA.items()):
        y = 474 + k * 58; x = 150; bw = 400
        f.text(x - 14, y + 28, lab, 22, ORG if k else TXT, 700, "end")
        for (cn, c, tc), v in zip(cols, vals):
            w = bw * v; f.rect(x, y, w, 40, c, 1, "#FFFFFF", 1.5, rx=4)
            if w > 46: f.text(x + w / 2, y + 28, f"{100 * v:.0f}%", 20, tc, 700)
            x += w
    lx = 150
    for cn, c, _ in cols:
        f.rect(lx, 600, 20, 16, c, 1, rx=3); f.text(lx + 26, 614, cn, 18, SUB, 400, "start"); lx += 26 + len(cn) * 15 + 30
    f.text(300, 652, "不透明表面兩層就讓穿透率 < 0.001（0.01 × 0.01）", 20, NAVY, 700)
    f.text(300, 680, "=> 提前終止放寬到 1e-3 幾乎不改畫面", 20, NAVY, 700)
    # ── 光柵器 ──
    f.section(736, "一條光線上的混合")
    ws = [0.55, 0.30, 0.10, 0.035, 0.0125, 0.0016, 0.0008, 0.0004]; stop = 5
    bx0, base, bw, gap, scl = 60, 966, 46, 18, 330
    for i, w in enumerate(ws):
        x = bx0 + i * (bw + gap); h = max(w * scl, 6); after = i > stop; skipped = w < 0.002
        col = "#C9D3DD" if after else (ORG2 if skipped else ORG); op = 0.6 if after else (0.55 if skipped else 1)
        f.rect(x, base - h, bw, h, col, op, rx=5); f.text(x + bw / 2, base + 28, f"{i + 1}", 19, SUB)
    f.line([(40, base), (560, base)], SUB, 3)
    xs = bx0 + (stop + 1) * (bw + gap) - gap / 2
    f.line([(xs, 770), (xs, base + 4)], NAVY, 4, "9,7"); f.text(xs + 10, 790, "前向：穿透率", 20, NAVY, 700, "start"); f.text(xs + 10, 816, "< 0.001", 20, NAVY, 700, "start")
    f.text(xs + 10, 842, "混完這顆就停", 20, NAVY, 700, "start")
    xk = bx0 + 5 * (bw + gap) + bw / 2; f.arrow((xk - 40, 872), (xk - 4, base - 16), ORG, 3, 12)
    f.text(xk - 46, 862, "反向：貢獻 < 0.002", 20, ORG, 700, "end"); f.text(xk - 46, 888, "不回傳梯度", 20, ORG, 700, "end")
    f.text(300, 1030, "長條高度＝這一顆對像素的貢獻 T·α（由前到後）", 19, SUB)
    f.text(300, 1070, "另外：跳過空的格子（精確外接盒）、數學等價化簡", 19, SUB)
    f.save(out)

# ═════════ 結果：訓練時間（只算訓練／含資料準備） ═════════
def R_time(out):
    f = Fig(700, 500); f.card("訓練時間（同一張 RTX 3090）")
    x0, xw, hmax = 190, 400, 80.0; sc = xw / hmax
    groups = [("只算訓練", [("CityGaussianV2", [(3.54, STEEL, 0.55, "粗模型 3.5"), (67.65, STEEL, 1, "分塊訓練 67.7")], "71.2 h"),
                          ("我們", [(1.26, ORG, 1, "")], "1.26 h")], "快 56 倍"),
              ("含資料準備", [("CityGaussianV2", [(3.54, STEEL, 0.55, ""), (67.65, STEEL, 1, "")], "≥ 71.2 h ＊"),
                            ("我們", [(1.67, ORG2, 1, ""), (1.26, ORG, 1, "")], "2.93 h")], "快 24 倍以上")]
    y = 92
    for gname, rows, ratio in groups:
        f.text(26, y + 6, gname, 23, NAVY, 700, "start"); f.text(674, y + 6, ratio, 23, ORG, 700, "end"); y += 22
        for lab, segs, tot in rows:
            x = x0; ours = lab == "我們"
            f.text(x0 - 14, y + 30, lab, 22, ORG if ours else TXT, 700, "end")
            for v, c, op, t in segs:
                w = v * sc; f.rect(x, y + 6, max(w, 4), 34, c, op, rx=4)
                if t and w > 160: f.text(x + w / 2, y + 30, t, 18, "#FFFFFF", 700)
                x += w
            f.text(x + 10, y + 31, tot, 22, ORG if ours else TXT, 700, "start"); y += 50
        y += 26
    lx = 26
    for c, op, t in ((STEEL, 0.55, "粗模型 3.5 h"), (STEEL, 1, "分塊訓練"), (ORG2, 1, "資料準備"), (ORG, 1, "訓練")):
        f.rect(lx, 381, 22, 18, c, op, rx=3); f.text(lx + 30, 397, t, 18, SUB, 400, "start"); lx += 30 + len(t) * 17 + 24
    f.text(26, 428, "資料準備（我們 1.67 h）：單目深度、SfM 校正、分塊、遮罩、海面", 18, SUB, 400, "start")
    f.text(26, 454, "＊CityGaussianV2 另需單目深度估計（同一支程式，未另計時）", 18, SUB, 400, "start")
    f.text(26, 480, "兩邊都不含 COLMAP（相同輸入）", 18, SUB, 400, "start")
    f.save(out)

# ═════════ 結果：訓練顯存（每塊峰值配置量，兩邊都是範圍） ═════════
CG_ALLOC_MIB = [10311, 9059, 7998, 7300, 11854, 9755, 9248, 8189, 13887, 12192, 10845, 9516, 12404, 13327, 14559, 8767]   # b0~b9 release、b10~b15 計時重跑（71.2 h 的來源）
CG_COARSE_MIB = 7116
OURS_ALLOC_GB = [1.374, 2.482, 2.431, 2.205, 3.106, 1.774, 1.427, 2.126, 2.244, 1.912, 1.949, 2.369, 1.503, 2.238, 2.758, 1.859]   # fs1207_final run_summary
def R_vram(out):
    f = Fig(700, 500); f.card("訓練顯存（每塊峰值）")
    y0, y1, gmax = 420, 96, 16.0; sc = (y0 - y1) / gmax; Y = lambda g: y0 - g * sc
    for g in (0, 4, 8, 12, 16):
        f.line([(110, Y(g)), (650, Y(g))], "#FFFFFF", 1.5, op=0.9); f.text(100, Y(g) + 7, f"{g}", 19, SUB, 400, "end")
    f.text(40, Y(8), "GB", 19, SUB, 400, "middle")
    f.line([(110, Y(6)), (650, Y(6))], RED, 2.5, "8,6"); f.text(648, Y(6) - 8, "筆電 RTX 4050（6 GB）", 18, RED, 700, "end")
    cols = [("CityGaussianV2", [m / 1024 for m in CG_ALLOC_MIB], STEEL, 250), ("我們", OURS_ALLOC_GB, ORG, 500)]
    rng = np.random.default_rng(1)
    for lab, vals, c, cx in cols:
        lo, hi = min(vals), max(vals)
        f.rect(cx - 46, Y(hi), 92, Y(lo) - Y(hi), c, 0.35, c, 2, rx=6)
        for v in vals: f.circle(cx + rng.uniform(-30, 30), Y(v), 5.5, c, 0.95, "#FFFFFF", 1.2)
        f.text(cx, Y(hi) - 14, f"{lo:.1f}～{hi:.1f} GB", 24, ORG if lab == "我們" else TXT, 700)
        f.text(cx, y0 + 34, lab, 22, ORG if lab == "我們" else TXT, 700)
    cgc = CG_COARSE_MIB / 1024; f.line([(250 - 62, Y(cgc)), (250 + 62, Y(cgc))], NAVY, 3); f.text(250 + 68, Y(cgc) + 6, f"粗模型 {cgc:.1f}", 18, NAVY, 700, "start")
    f.text(350, 488, "每點＝一塊；PyTorch 峰值配置量。保留量：CityGaussianV2 11.9～22.8、我們 2.2～4.5 GB", 16, SUB)
    f.save(out)

# ═════════ 結果：三組定性圖（C 改成像 A 的放大版型）═════════
def R_qual(src, outdir):
    def fit169(im):
        a = 16 / 9; tw = min(im.width, round(im.height * a)); th = min(im.height, round(im.width / a)); l, t = (im.width - tw) // 2, (im.height - th) // 2
        return im.crop((l, t, l + tw, t + th)), l, t
    def zoom(key, title, view, box, kind="rgb"):
        f = Fig(600, 800); f.card(title)
        ld = lambda m: Image.open(f"{src}/{view}_{m}_{kind}.jpg")
        cg, ours = ld("citygs"), ld("ours"); bx, by, bs = box
        ctx, l, t = fit169(ours); cw, ch = 568, 319.5; s = cw / ctx.width
        f.img(16, 80, cw, ch, ctx); f.rect(16 + (bx - l) * s, 80 + (by - t) * s, bs * s, bs * s, "none", 0, RED, 4, rx=0)
        y = 80 + ch + 22; zs = 276
        for k, (im, lab, col) in enumerate(((cg, "CityGaussianV2", TXT), (ours, "我們", ORG))):
            x = 16 + k * (zs + 16); f.img(x, y, zs, zs, im.crop((bx, by, bx + bs, by + bs)), border=RED, bw=4)
            f.text(x + zs / 2, y + zs + 40, lab, 28, col, 700)
        f.save(f"{outdir}/{key}")
    zoom("A_建築與道路", "A｜建築與道路細節", "0534", (420, 590, 300))
    zoom("C_濱海區域", "C｜濱海區域", "coast0540", (330, 100, 540))
    # B：F1 精確度圖（上下兩張），圖例置中
    f = Fig(600, 800); f.card("B｜表面幾何")
    for k, (m, lab, col) in enumerate((("citygs", "CityGaussianV2", TXT), ("ours", "我們", ORG))):
        im = Image.open(f"{src}/0534_{m}_prec.png").convert("RGB"); ctx, _, _ = fit169(im); cw = 500; ch = cw * 9 / 16; x0 = 50; y = 80 + k * (ch + 52)
        f.img(x0, y, cw, ch, ctx); f.text(300, y + ch + 36, lab, 28, col, 700)
    items = [("#D2D5DA", "貼在真實表面上"), ("#D9481C", "偏離真實表面（> 0.65 m）")]
    widths = [26 + 12 + sum(21 if ord(c) > 127 else 11.5 for c in t) for _, t in items]; x = (600 - sum(widths) - 28) / 2; ly = 772
    for (c, t), wd in zip(items, widths):
        f.rect(x, ly - 19, 26, 20, c, 1, "#FFFFFF", 1, rx=4); f.text(x + 38, ly, t, 21, SUB, 400, "start"); x += wd + 28
    f.save(f"{outdir}/B_表面幾何")

# ═════════ 消融：海面（同視角）＋拿掉一項的地下層長條 ═════════
def A_sea(out):
    f = Fig(700, 540); f.card("有無海面機制：同一塊、同一視角")
    sheet = Image.open(f"{SRC}/lab_seaabl_b4.png").convert("RGB"); tw, rh = 1600, sheet.height / 3
    tile = lambda r, c: sheet.crop((c * tw, round(r * rh + (rh - 900)), (c + 1) * tw, round(r * rh + rh)))
    iw, ih, gap = 316, 177.75, 20; x0 = (700 - 2 * iw - gap) / 2
    for c, (lab, col, sc_) in enumerate((("拿掉海面機制", TXT, 1), ("完整方法", ORG, 0))):
        x = x0 + c * (iw + gap); f.text(x + iw / 2, 100, lab, 25, col, 700)
        for r, row in enumerate((1, 2)): f.img(x, 116 + r * (ih + 12), iw, ih, tile(row, sc_))
    f.text(350, 520, "兩個模型只差海面機制（第 4 塊）", 18, SUB)
    f.save(out)

def A_under(out):
    f = Fig(700, 500); f.card("拿掉一項後的地下層（三塊平均）")
    rows = [("完整方法", 1.87, ORG), ("逐貢獻深度上限", 5.00, NAVY), ("三段低解析度", 3.97, STEEL), ("只補前面", 3.94, STEEL), ("鄰域平面", 2.79, STEEL)]
    x0, sc = 236, 52
    for k, (lab, v, c) in enumerate(rows):
        y = 90 + k * 66; w = v * sc
        f.text(x0 - 14, y + 31, lab, 22, ORG if k == 0 else TXT, 700, "end"); f.rect(x0, y + 6, w, 38, c, 1 if k < 2 else 0.85, rx=5)
        f.text(x0 + w + 10, y + 33, f"{v:.1f} 層" + ("" if k == 0 else f"（×{v / 1.87:.1f}）"), 21, ORG if k == 0 else TXT, 700, "start")
    f.text(350, 470, "地下層＝地面下方的面元覆蓋層數；b1／b4／b2 平均，拿掉一項重訓該塊", 17, SUB)
    f.save(out)

# ═════════ 消融（二）：步數與顆數的取捨 ═════════
def A_trade(out):
    f = Fig(700, 500); f.card("步數與顆數：時間換畫質")
    pts = [("14k 步、180 萬", 0.98, 28.072, ".703", "2.7 GB"), ("16k 步、180 萬", 1.11, 28.102, ".708", "2.7 GB"), ("16k 步、210 萬（最終）", 1.17, 28.139, ".709", "3.1 GB")]
    X = lambda h: 110 + (h - 0.92) / (1.23 - 0.92) * 540; Y = lambda p: 420 - (p - 28.0) / 0.18 * 320
    for p in (28.00, 28.05, 28.10, 28.15):
        f.line([(110, Y(p)), (650, Y(p))], "#FFFFFF", 1.5, op=0.9); f.text(100, Y(p) + 7, f"{p:.2f}", 18, SUB, 400, "end")
    for h in (0.95, 1.05, 1.15): f.text(X(h), 448, f"{h:.2f}", 18, SUB)
    f.text(380, 480, "純訓練時間（小時，16 塊）", 19, SUB); f.text(70, 82, "PSNR（dB）", 18, SUB, 400, "start")
    f.line([(X(a[1]), Y(a[2])) for a in pts], NAVY, 3)
    pos = [(12, 40, "start"), (-16, -44, "end"), (-16, -62, "end")]
    for k, (lab, h, p, fl, vr) in enumerate(pts):
        last = k == 2; f.circle(X(h), Y(p), 11 if last else 8, ORG if last else NAVY, 1, "#FFFFFF", 2)
        dx, dy, ax = pos[k]
        f.text(X(h) + dx, Y(p) + dy, lab, 20, ORG if last else TXT, 700, ax)
        f.text(X(h) + dx, Y(p) + dy + 25, f"PSNR {p:.2f}・F1 {fl}・峰值 {vr}", 17, SUB, 400, ax)
    f.save(out)

# ═════════ 結尾：網站上的測試視角對照照片 ═════════
def comparisons(outdir, site="outputs/site/img"):
    man = json.load(open(f"{site}/manifest.json"))["frames"]
    os.makedirs(outdir, exist_ok=True)
    for fr in man:
        v = fr["id"]; ims = [Image.open(f"{site}/{v}_{m}.webp").convert("RGB") for m in ("citygs", "ours", "gt")]
        f = Fig(1500, 330); f.card(None, 0.42)
        iw, ih = 470, 264.4
        labs = (f"CityGaussianV2　{fr['psnr_citygs']:.2f} dB", f"我們　{fr['psnr_ours']:.2f} dB" + ("（反例）" if fr["delta"] < 0 else ""), "真實照片")
        for k, (im, lab, col) in enumerate(zip(ims, labs, (TXT, ORG, SUB))):
            x = 20 + k * (iw + 20); f.img(x, 16, iw, ih, im); f.text(x + iw / 2, 316, lab, 24, col, 700)
        f.save(f"{outdir}/對照_{v}")

# ═════════ 方法（三）＋消融：深度上限畫在真實訓練影像上（lab tools/probe/cap_view_1207.py 的 npz）═════════
def _heat(gt, W, flat=None, wmax=0.3, dim=0.82):
    """真實影像（稍微壓暗）＋躺平表面淡藍＋落在校正表面後方的貢獻 W（紅，越不透明越多）。"""
    im = gt.astype(np.float32) * dim
    if flat is not None:
        a = 0.28 * flat[..., None]; im = im * (1 - a) + np.array([120, 190, 235]) * a
    a = np.clip(W / wmax, 0, 1)[..., None] * 0.9; im = im * (1 - a) + np.array([235, 60, 30]) * a
    return Image.fromarray(im.clip(0, 255).astype(np.uint8))

def _ray(f, x, y, w, h, d, lab, zcap, color_front, title, lo=0.93, hi=1.17):
    """一條光線上的逐顆貢獻：橫軸＝深度相對校正深度（0＝表面），長條高＝T·α；落在上限（表面後 1%）後方的畫紅。"""
    zs = zcap / 1.01; zi, ww = d[f"ray_{lab}_zi"], d[f"ray_{lab}_w"]; r = zi / zs
    X = lambda v: x + (min(max(v, lo), hi) - lo) / (hi - lo) * w
    f.line([(x, y + h), (x + w, y + h)], SUB, 2)
    for t, s_ in ((0.95, "−5%"), (1.0, "表面"), (1.05, "+5%"), (1.10, "+10%"), (1.15, "+15%")):
        f.line([(X(t), y + h), (X(t), y + h + 6)], SUB, 2); f.text(X(t), y + h + 26, s_, 17, NAVY if t == 1.0 else SUB, 700 if t == 1.0 else 400)
    f.line([(X(1.0), y + 4), (X(1.0), y + h)], NAVY, 3, "7,5")
    hmax = max(0.25, float(ww.max()) if len(ww) else 0.25)
    for zz, wv in sorted(zip(r, ww), key=lambda t: -t[1]):
        hh = max(wv / hmax * (h - 10), 2); behind = zz > 1.01
        f.rect(X(zz) - 4, y + h - hh, 8, hh, RED if behind else color_front, 0.9, rx=1)
    beh = float(ww[r > 1.01].sum())
    f.text(x, y - 6, title, 21, ORG if lab == "full" else TXT, 700, "start")
    f.text(x + w, y - 6, f"表面後方的貢獻 {beh:.2f}", 20, RED if beh > 0.05 else SUB, 700, "end")
    return beh

def M3(out, npz):
    d = np.load(npz); f = Fig(600, 1110); f.card("深度上限與海面錨定")
    f.section(108, "真實訓練影像：上限套在哪裡")
    H, W = d["gt"].shape[:2]; iw = 568; ih = iw * H / W
    f.img(16, 126, iw, ih, _heat(d["gt"], d["W_nocap"], d["flat"]), crop=False)
    px, py = d["px"]; sx = iw / W
    f.circle(16 + px * sx, 126 + py * sx, 10, "none", 0, "#FFFFFF", 3); f.circle(16 + px * sx, 126 + py * sx, 3, "#FFFFFF")
    y = 126 + ih + 26
    f.rect(26, y - 15, 22, 16, "#78BEEB", 0.9, rx=3); f.text(56, y, "躺平表面（地面、屋頂）", 19, SUB, 400, "start")
    f.rect(290, y - 15, 22, 16, "#EB3C1E", 0.9, rx=3); f.text(320, y, "拿掉上限時，表面後方的貢獻", 19, SUB, 400, "start")
    y += 52; f.section(y, "白圈那個像素的光線")
    zc = float(d["zcap"][0])
    _ray(f, 40, y + 46, 520, 92, d, "nocap", zc, NAVY, "拿掉上限")
    _ray(f, 40, y + 196, 520, 92, d, "full", zc, ORG, "完整方法")
    f.text(300, y + 344, "橫軸＝比校正深度深多少；長條＝每顆的貢獻 T·α", 18, SUB)
    y += 384; f.section(y, "海面：每格一顆，固定在海面上")
    f.img(16, y + 18, 568, 1110 - y - 34, Image.open(f"{SRC}/sea_layer.png"))
    f.save(out)

def A_cap(out, npzs):
    f = Fig(700, 590); f.card("有無深度上限：真實訓練影像上")
    iw = 316; gap = 20; x0 = (700 - 2 * iw - gap) / 2
    for c, (lab, col, key) in enumerate((("拿掉深度上限", TXT, "W_nocap"), ("完整方法", ORG, "W_full"))):
        x = x0 + c * (iw + gap); f.text(x + iw / 2, 100, lab, 25, col, 700)
        for r, p in enumerate(npzs[:2]):
            d = np.load(p); H, W = d["gt"].shape[:2]; ih = iw * H / W; y = 116 + r * (ih + 34)
            f.img(x, y, iw, ih, _heat(d["gt"], d[key]), crop=False)
            m = float(d[key][d["flat"]].mean()); f.text(x + iw / 2, y + ih + 24, f"表面後方的貢獻：平均 {m:.2f}", 18, RED if m > 0.1 else SUB, 700)
    f.rect(108, 554, 22, 16, "#EB3C1E", 0.9, rx=3); f.text(138, 569, "紅＝落在校正表面後方的貢獻（藏在地面、屋頂下的面元）", 18, SUB, 400, "start")
    f.save(out)

# ═════════ 結果：每步時間拆解（lab task_mech_time.sh 的逐段計時 log）＋56 倍從哪來 ═════════
def R_step(out, log):
    sys.path.insert(0, "tools"); from plot_time_alloc import parse_mech
    seg, real, hooks, cls, nsteps, N = parse_mech(log); w = {k: v[1] for k, v in seg.items()}
    other = sum(v for k, v in w.items() if k not in (3, 4, 6, 7, 9, 0))
    cats = [("前向算繪", w[3], ORG), ("反向傳播", w[6], NAVY), ("損失計算", w[4], STEEL), ("密度控制", w[7], ORG2),
            ("優化器", w[9], "#5C7F9E"), ("其他", w[0] + other, "#9AAABB")]
    tot = sum(v for _, v, _ in cats)
    f = Fig(700, 520); f.card("每一步的時間花在哪（我們，第 4 塊）")
    x0, bw = 40, 620; x = x0
    for nm, v, c in cats:
        ww = bw * v / tot; f.rect(x, 96, ww, 64, c, 1, "#FFFFFF", 2, rx=4)
        if ww > 54: f.text(x + ww / 2, 136, f"{100 * v / tot:.0f}%", 22, "#FFFFFF", 700)
        x += ww
    lx, ly = 40, 196
    for i, (nm, v, c) in enumerate(cats):
        xx = lx + (i % 3) * 210; yy = ly + (i // 3) * 34
        f.rect(xx, yy - 16, 20, 18, c, 1, rx=3); f.text(xx + 28, yy, f"{nm} {100 * v / tot:.0f}%", 20, TXT, 400, "start")
    f.text(350, 290, "平均一步約 16 ms（純訓練 4,195 s ÷ 16 塊 ÷ 16k 步）", 19, SUB)
    f.text(350, 316, "比例取自第 4 塊逐段計時；其他＝資料載入、MCMC 雜訊、排程等", 16, SUB)
    # 56 倍從哪來
    f.section(360, "56 倍從哪來", 23)
    rows = [("步數", "60k → 16k", "3.75 倍"), ("每一步", "254 → 16 ms", "15.5 倍"), ("粗模型", "3.54 h → 不用", "")]
    for k, (a_, b_, c_) in enumerate(rows):
        yy = 398 + k * 36
        f.text(60, yy, a_, 21, TXT, 700, "start"); f.text(180, yy, b_, 21, TXT, 400, "start"); f.text(640, yy, c_, 22, ORG, 700, "end")
    f.text(350, 506, "CityGaussianV2 每步 254 ms＝67.65 h ÷（16 塊 × 60k 步）；每塊顆數平均多約 4 倍、每步兩次反向", 15, SUB)
    f.save(out)

# ═════════ 痛點：海面浮塊遮住多少訓練畫面（lab tools/probe/sea_floater_cost_1207.py，有海面的 12 塊）═════════
def R_seapain(out, src="outputs/lab/seacost1207"):
    import glob as _g
    agg = {m: dict(N=0, F=0, cov=[], mx=0, fa=0, fn=0) for m in ("citygs", "nosea", "full")}
    for p in _g.glob(f"{src}/b*.json"):
        for m, r in json.load(open(p))["models"].items():
            a = agg[m]; a["N"] += r["N"]; a["F"] += r["float_N"]
            if "gpu" in r:
                a["cov"].append(r["float_cover_mean"]); a["mx"] = max(a["mx"], r["float_cover_max"]); a["fa"] += r["gpu"]["all"]["fwdbwd_ms"]; a["fn"] += r["gpu"]["no_float"]["fwdbwd_ms"]
    f = Fig(700, 500); f.card("海面浮塊遮住多少訓練畫面")
    rows = [("CityGaussianV2", "citygs", STEEL), ("我們拿掉海面機制", "nosea", NAVY), ("我們（完整方法）", "full", ORG)]
    x0, sc = 250, 300 / 0.15
    for k, (lab, m, c) in enumerate(rows):
        a = agg[m]; mean = float(np.mean(a["cov"])); y = 104 + k * 92
        f.text(x0 - 14, y + 30, lab, 21, ORG if m == "full" else TXT, 700, "end")
        f.rect(x0, y + 8, max(mean * sc, 4), 36, c, 1, rx=5); f.text(x0 + max(mean * sc, 4) + 10, y + 34, f"平均 {100 * mean:.1f}%", 22, ORG if m == "full" else TXT, 700, "start")
        f.text(350, y + 72, f"單張最多遮住 {100 * a['mx']:.0f}%｜浮塊 {a['F'] / 1e4:.1f} 萬顆（{100 * a['F'] / a['N']:.2f}%）｜佔算繪 {100 * (1 - a['fn'] / a['fa']):.1f}%", 17, SUB, 400)
    f.text(26, 420, "每塊均勻抽 16 張訓練影像；浮塊＝海面上方 5 m 以上、不透明度 > 0.02 的高斯", 17, SUB, 400, "start")
    f.text(26, 446, "遮住＝只算繪浮塊時 alpha > 0.5 的畫面比例（這些像素的監督被浮塊吃掉）", 17, SUB, 400, "start")
    f.text(26, 472, "有海面的 12 塊合計；拿掉海面機制的純訓練反而快 4.6%（浮塊本身佔的算繪量很小）", 17, SUB, 400, "start")
    f.save(out)

# ═════════ 研究動機：三大痛點各一格（1500x360，放第 4 頁文字下方）═════════
def R_pain3(out, coast="outputs/lab/cmp1207/coast0540_citygs_rgb.jpg"):
    f = Fig(1500, 360); pw, gap = 480, 30
    for k, t in enumerate(("① 訓練慢、顯存大", "② 平均深度掩蓋地下層", "③ 海面浮塊遮住畫面")):
        x = k * (pw + gap); f.rect(x, 0, pw, 360, "#FFFFFF", 0.42, rx=10); f.text(x + pw / 2, 46, t, 28, NAVY, 700)
    # ① 時間與顯存（CityGaussianV2，同一張 RTX 3090）
    x0, bw = 30, 330; sc = bw / 72.0
    f.text(x0, 96, "訓練時間（同一張 RTX 3090）", 19, SUB, 400, "start")
    f.rect(x0, 110, 3.54 * sc, 34, STEEL, 0.55, rx=4); f.rect(x0 + 3.54 * sc, 110, 67.65 * sc, 34, STEEL, 1, rx=4)
    f.text(x0 + 3.54 * sc + 67.65 * sc / 2, 134, "粗模型＋16 塊分塊訓練", 17, "#FFFFFF", 700); f.text(x0 + bw + 12, 135, "71.2 h", 23, TXT, 700, "start")
    f.text(x0, 196, "每塊訓練顯存（峰值）", 19, SUB, 400, "start")
    gsc = bw / 16.0; f.line([(x0, 254), (x0 + bw, 254)], SUB, 2)
    for g in (0, 4, 8, 12, 16): f.line([(x0 + g * gsc, 254), (x0 + g * gsc, 260)], SUB, 2); f.text(x0 + g * gsc, 282, f"{g}", 16, SUB)
    f.rect(x0 + 7.1 * gsc, 214, (14.2 - 7.1) * gsc, 34, STEEL, 1, rx=4); f.text(x0 + 10.65 * gsc, 238, "7.1～14.2 GB", 18, "#FFFFFF", 700)
    f.line([(x0 + 6 * gsc, 206), (x0 + 6 * gsc, 256)], RED, 3, "6,4"); f.text(x0 + 6 * gsc - 6, 304, "6 GB 筆電顯卡", 17, RED, 700, "end")
    f.text(240, 338, "CityGaussianV2；粗模型這一步就要 6.9 GB", 17, SUB)
    # ② 平均深度：前後各一層，平均剛好落在表面
    x1 = pw + gap; gy = 236
    f.add(f'<rect x="{x1 + 40}" y="{gy}" width="{pw - 80}" height="70" fill="#8DA6BC" fill-opacity="0.35"/>')
    f.line([(x1 + 40, gy), (x1 + pw - 40, gy)], NAVY, 4); f.text(x1 + pw - 46, gy + 30, "真實表面", 18, NAVY, 700, "end")
    cam = (x1 + 70, 92); end = (x1 + 330, 320)
    f.add(f'<path d="M{cam[0] - 22},{cam[1] - 14} h34 v28 h-34 z" fill="{NAVY}"/>')
    f.line([cam, end], SUB, 3, "9,7")
    P = lambda t: (cam[0] + (end[0] - cam[0]) * t, cam[1] + (end[1] - cam[1]) * t)
    ts = (gy - cam[1]) / (end[1] - cam[1]); tf, tb = ts - 0.22, ts + 0.22
    (xa, ya), (xb, yb), (xs, ys) = P(tf), P(tb), P(ts)
    f.disk(xa, ya, 56, 0, ORG, 10); f.disk(xb, yb, 56, 0, RED, 10)
    f.text(xa + 40, ya - 4, "前面一層", 18, ORG, 700, "start"); f.text(xb + 40, yb + 6, "地下一層", 18, RED, 700, "start")
    f.circle(xs, ys, 8, "#FFFFFF", 1, NAVY, 3); f.text(xs + 16, ys - 12, "平均深度＝表面 ✓", 19, NAVY, 700, "start")
    f.text(x1 + pw / 2, 338, "深度 loss 只看平均 => 地下那一層不會被罰", 18, SUB)
    # ③ 海面浮塊（CityGaussianV2 的海岸畫面）
    x2 = 2 * (pw + gap); im = Image.open(coast).convert("RGB").crop((240, 60, 1040, 510))
    f.img(x2 + 24, 70, pw - 48, (pw - 48) * im.height / im.width, im, crop=False)
    f.text(x2 + pw / 2, 338, "CityGaussianV2：平均遮住訓練畫面 10%、單張最多 74%", 17, SUB)
    f.save(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/PPT圖_v2"); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); want = lambda k: not a.only or k in a.only
    if want("M1"): M1(f"{a.out}/方法一_前處理")
    if want("M2"): M2(f"{a.out}/方法二_增生與精簡")
    if want("M4"): M4(f"{a.out}/方法四_壓縮與光柵器")
    if want("Rt"): R_time(f"{a.out}/結果_訓練時間")
    if want("Rv"): R_vram(f"{a.out}/結果_訓練顯存")
    if want("Rq"): R_qual("outputs/lab/cmp1207", a.out)
    if want("As"): A_sea(f"{a.out}/消融_海面")
    if want("Au"): A_under(f"{a.out}/消融_地下層")
    if want("At"): A_trade(f"{a.out}/消融_步數顆數")
    if want("Cmp"): comparisons(f"{a.out}/對照照片")
    import glob as _g
    cv = ["outputs/lab/capview1207/b1/cap_view_1_1.npz", "outputs/lab/capview1207/b4/cap_view_4_1.npz"]   # 沒有水面的兩個視角（水面像素的校正深度不是訓練用的海面上限）
    if want("M3") and os.path.exists(cv[0]): M3(f"{a.out}/方法三_深度上限與海面", cv[0])
    if want("Ac") and os.path.exists(cv[1]): A_cap(f"{a.out}/消融_深度上限", cv)
    ml = sorted(_g.glob("outputs/lab/mech1207/mech_time_tune_b4_s16000_*.log"))
    if want("Rp"): R_seapain(f"{a.out}/痛點_海面浮塊")
    if want("Rp3"): R_pain3(f"{a.out}/研究動機_三大痛點")
    if want("Rs") and ml: R_step(f"{a.out}/結果_每步時間", ml[-1])

if __name__ == "__main__":
    main()
