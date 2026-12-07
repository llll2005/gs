"""海報流程圖 v8（12-06 使用者：幾何先驗與海面與分塊合成一格「前處理」、拿掉時間點小字；格內左右兩小欄＋小箭頭表示先後）。
以下為 v7 的說明：
海報流程圖 v7（12-06 使用者：「海面是在分塊訓練前做完嗎？不是的話箭頭沒意義」=> 欄位照實際發生的時間排）：
- 第 2、3 欄只放「訓練前做一次」的事，且照相依順序：深度與分塊（只要輸入）→ 逐塊準備（遮罩、海面、起點都要先有校正深度和分塊）；訓練中的海面機制放進循環（損失：海面深度上限；密度控制：浮塊收回；2D 高斯：海面層釘在海面）。
- 每欄標題下一行小字＝時間點（資料／訓練前做一次／每塊重複這個循環／訓練後）。
以下沿用 v6 的說明：

- 左邊三欄（輸入／幾何先驗／海面）圖片大小、高度、位置統一；合併輸出欄同一個圖高。
- 能合併的機制合成一行（例：L1＋SSIM＋L2，只有「＋L2」橘色）。
- 方法圖不跟 CityGS 比：海面欄改成我們自己的處理（海面錨定層、收回浮塊後的海面）；圖例＝「本研究提出或改良」。
- 分塊訓練畫成流程（像 v4）：2D 高斯 → 算繪器 → 算繪結果 → 損失 →（梯度）→ 密度控制 → 回到 2D 高斯。
其餘同 v5：尺寸＝海報中間空白區 1681 x 741 pt；字級 pt＝印出來的大小（標題 32、機制 24、圖說 20）；不放數字；真實小圖（tools/poster_thumbs_v5.py）。
用法：python tools/poster_pipeline_fig_v6.py [--out 紀錄/海報圖/流程圖_v6]
最終配方定了要加的機制：改 ROWS／LOSS／DENS／RENDER 這幾個清單。
"""
import argparse, base64, io, os, subprocess
from PIL import Image

W, H = 1681, 741
FONT = "Noto Sans CJK TC"
NAVY, TXT, SUB, ORG, LINE, PANEL, BOX = "#1F4E79", "#1F3B57", "#4A6178", "#C2611F", "#C5D6E6", "#F4F8FC", "#FFFFFF"
M, GAP, HEAD = 18, 16, 50
FS_T, FS_B, FS_M, FS_C = 32, 26, 24, 20     # 區塊標題／方框標題／機制／圖說
LH = 31
SRC = "紀錄/海報圖/素材"
IMG_H = 150                                  # 左三欄＋輸出欄的圖高（統一）

out = []
def add(s): out.append(s)
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def text(x, y, s, size=FS_M, fill=TXT, weight=400, anchor="start"):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')
def rich(x, y, segs, size=FS_M):
    """segs：[(文字, 是否我們的設計), ...] 一行；我們的＝橘字粗體。"""
    sp = "".join(f'<tspan fill="{ORG if o else TXT}" font-weight="{700 if o else 400}">{esc(t)}</tspan>' for t, o in segs)
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}">{sp}</text>')
def items(x, y, lines, size=FS_M, lh=LH):
    """lines：每行是 (文字, ours) 或 [(文字, ours), ...]；圓點顏色＝整行都是我們的才橘色。"""
    for ln in lines:
        bullet = not (isinstance(ln, tuple) and len(ln) == 3 and ln[2] is False)
        segs = [ln[:2]] if isinstance(ln, tuple) else ln
        allo = all(o for _, o in segs)
        if bullet: add(f'<circle cx="{x + 5:.1f}" cy="{y - size * 0.34:.1f}" r="4" fill="{ORG if allo else TXT}"/>')
        rich(x + 16, y, segs, size)
        y += lh
    return y
def img(x, y, w, name, h=None):
    """置中裁成 w x h（h 預設＝IMG_H），外框細線。"""
    h = h or IMG_H
    im = Image.open(f"{SRC}/{name}").convert("RGB"); a = w / h
    tw = min(im.width, round(im.height * a)); th = min(im.height, round(im.width / a))
    l, t = (im.width - tw) // 2, (im.height - th) // 2; im = im.crop((l, t, l + tw, t + th))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" '
        f'href="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}"/>')
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
    return h
def panel(x, w, title):
    add(f'<rect x="{x}" y="{M}" width="{w}" height="{H - 2 * M}" rx="10" fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>')
    add(f'<path d="M{x},{M + 10} a10,10 0 0 1 10,-10 h{w - 20} a10,10 0 0 1 10,10 v{HEAD - 10} h{-w} z" fill="{NAVY}"/>')
    text(x + w / 2, M + HEAD / 2 + FS_T * 0.36, title, FS_T, "#FFFFFF", 700, "middle")
def box(x, y, w, h, title):
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{BOX}" stroke="{NAVY}" stroke-width="2.5"/>')
    text(x + w / 2, y + 36, title, FS_B, NAVY, 700, "middle")
def chevron(x):
    cy = H / 2
    add(f'<path d="M{x + 3},{cy - 22} L{x + GAP - 3},{cy} L{x + 3},{cy + 22}" fill="none" stroke="{NAVY}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
def arrow(pts, label=None, lx=0, ly=0, color=NAVY, dash=False):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = 'stroke-dasharray="10,7"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3.5" {da} stroke-linejoin="round"/>')
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    import math
    a = math.atan2(y2 - y1, x2 - x1); s = 14
    p1 = (x2 - s * math.cos(a - 0.45), y2 - s * math.sin(a - 0.45)); p2 = (x2 - s * math.cos(a + 0.45), y2 - s * math.sin(a + 0.45))
    add(f'<path d="M{p1[0]:.1f},{p1[1]:.1f} L{x2:.1f},{y2:.1f} L{p2[0]:.1f},{p2[1]:.1f} z" fill="{color}"/>')
    if label: text(lx, ly, label, FS_C, color, 700, "middle")
def caption(x, y, s, w): text(x + w / 2, y, s, FS_C, SUB, 400, "middle")

# ── 欄寬：左三欄一樣寬 ──
LW, OW = 235, 220
TW = W - 2 * M - 4 * GAP - 3 * LW - OW
COLS = [("輸入", LW), ("前處理", 2 * LW + GAP), ("分塊訓練", TW), ("合併輸出", OW)]
xs = []; _x = M
for _, w in COLS: xs.append(_x); _x += w + GAP
TOP = M + HEAD + 16

# 機制清單（True＝本研究提出或改良，橘字）
INPUT = [("空拍影像＋相機", False), ("SfM 稀疏點", False), ("單目深度", False)]
GEO = [("SfM 校正深度", True), ("4×4 分塊", False), ("顆數依 SfM 分配", True), ("不先訓練粗模型", True)]
SEA = [("塊外遮罩三區", True), ("偵測水體", True), ("海面當成平面", True), ("表面起點", True), ("鋪海面錨定層", True)]
GAUSS = [("顏色只學", True), ("看得到的方向", True, False), ("高階顏色少更新", True), ("增生後外觀放慢", True), ("海面層釘在海面", True)]
RENDER = [("三段低解析度", True), ("跳過空的格子", True), ("提前終止混合", True), ("反向跳過小貢獻", True), ("數學等價化簡", True)]
LOSS = [[("L1＋SSIM", False), ("＋L2", True)],
        [("法向一致・", False), ("深度集中", True)],
        ("逐貢獻、海面深度上限", True), ("鄰域平面", True), ("不透明度二元化", True), ("正則只算畫面內", True), ("幾何項隔步、半解析度", True)]
DENS = [("MCMC 增生搬家", False), ("往誤差大處增生", True), ("新點長在面內", True), ("最小 1 像素・依貢獻剪枝", True),
        ("刪掉透明、沒被看到的", True), ("合併相近的高斯", True), ("海上浮塊收回海面", True)]
BLOCKS = [("4×4 分塊、各自訓練", False), ("顆數依 SfM 分配", True), ("不先訓練粗模型", True)]
OUTPUT = [("盒內合併", False), ("新視角影像", False), ("表面幾何", False)]

def two_images_panel(k, a, ca, b, cb, lst):
    x, w = xs[k], COLS[k][1]; iw = w - 24
    img(x + 12, TOP, iw, a); caption(x + 12, TOP + IMG_H + 26, ca, iw)
    y2 = TOP + IMG_H + 40
    img(x + 12, y2, iw, b); caption(x + 12, y2 + IMG_H + 26, cb, iw)
    items(x + 12, y2 + IMG_H + 74, lst)

def build():
    add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
    for (t, w), x in zip(COLS, xs): panel(x, w, t)
    for k in range(len(COLS) - 1): chevron(xs[k] + COLS[k][1])

    two_images_panel(0, "input_sfm.png", "照片＋SfM 點", "depth_mono.png", "單目深度", INPUT)
    # 前處理：左小欄（校正深度、分塊）→ 右小欄（遮罩、海面、起點：要先有前兩者）
    px, pw = xs[1], COLS[1][1]; sg = 30; sw = (pw - 24 - sg) / 2; lx, rx = px + 12, px + 12 + sw + sg
    img(lx, TOP, sw, "depth_tri.png"); caption(lx, TOP + IMG_H + 26, "SfM 校正深度", sw)
    img(rx, TOP, sw, "mask.png"); caption(rx, TOP + IMG_H + 26, "塊外遮罩（三區）", sw)
    yb = TOP + IMG_H + 40
    img(lx, yb, sw, "blocks.png"); caption(lx, yb + IMG_H + 26, "4×4 分塊", sw)
    img(rx, yb, sw, "sea_layer.png"); caption(rx, yb + IMG_H + 26, "海面錨定層", sw)
    # ★ 12-06 使用者：箭頭要有意義 => 只畫一個「左小欄整體 → 右小欄整體」：右邊每一項都是逐塊做、而且都用到校正深度
    #   （遮罩用校正深度判定；海面物件要遮罩；起點＝校正深度反投影＋海面錨定層），不是兩列各自一對一
    cy = (TOP + yb + IMG_H) / 2
    arrow([(lx + sw + 4, cy), (rx - 4, cy)])   # 使用者：小箭頭放在四張圖正中間
    items(lx, yb + IMG_H + 74, GEO); items(rx, yb + IMG_H + 74, SEA)
    # ★ 12-06 使用者：輸出是「合併後的城市模型」，新視角算繪／表面幾何是拿模型做的事（v4 原本的畫法）
    ox, ow_ = xs[3], COLS[3][1]; oiw = ow_ - 24; y = TOP
    if os.path.exists(f"{SRC}/overview.png"):
        img(ox + 12, y, oiw, "overview.png", h=170); caption(ox + 12, y + 170 + 26, "城市級 2D 高斯模型", oiw); y += 170 + 40
    items(ox + 12, y + 24, [("16 塊盒內合併", False)]); y += 52
    text(ox + ow_ / 2, y + 22, "可以用來", FS_C, NAVY, 700, "middle"); y += 34
    img(ox + 12, y, oiw, "render.png", h=100); caption(ox + 12, y + 100 + 24, "新視角算繪", oiw); y += 100 + 36
    img(ox + 12, y, oiw, "normal.png", h=100); caption(ox + 12, y + 100 + 24, "表面幾何", oiw)
    text(xs[3] + COLS[3][1] / 2, H - M - 46, "橘字：本研究", FS_C, ORG, 700, "middle")
    text(xs[3] + COLS[3][1] / 2, H - M - 20, "提出或改良的設計", FS_C, ORG, 700, "middle")

    # ── 分塊訓練：上方分塊、下方流程 ──
    x0, w0 = xs[2], COLS[2][1]; L = x0 + 12; R = x0 + w0 - 12
    y1 = TOP                                 # 第一列方框
    h1 = 226
    gw = 204; rw = 214; ow = (R - L) - gw - rw - 2 * 34
    bx1, bx2, bx3 = L, L + gw + 34, L + gw + 34 + rw + 34
    box(bx1, y1, gw, h1, "2D 高斯"); items(bx1 + 14, y1 + 76, GAUSS)
    box(bx2, y1, rw, h1, "算繪器"); items(bx2 + 14, y1 + 76, RENDER)
    box(bx3, y1, ow, h1, "算繪結果"); img(bx3 + 12, y1 + 54, ow - 24, "render.png", h=h1 - 66)
    arrow([(bx1 + gw + 4, y1 + h1 / 2), (bx2 - 4, y1 + h1 / 2)])
    arrow([(bx2 + rw + 4, y1 + h1 / 2), (bx3 - 4, y1 + h1 / 2)])
    y2 = y1 + h1 + 44                        # 第二列方框
    h2 = H - M - 12 - y2
    dw = 300; lw = (R - L) - dw - 52
    bd, bl = L, L + dw + 52
    box(bl, y2, lw, h2, "損失（和照片比）"); items(bl + 14, y2 + 70, LOSS)
    box(bd, y2, dw, h2, "密度控制"); items(bd + 14, y2 + 70, DENS)
    arrow([(bx3 + ow / 2, y1 + h1 + 4), (bx3 + ow / 2, y2 - 4)])                                   # 算繪結果 → 損失
    arrow([(bl - 4, y2 + h2 / 2), (bd + dw + 4, y2 + h2 / 2)], "梯度", bl - 26, y2 + h2 / 2 - 16, ORG, dash=True)   # 損失 → 密度控制
    arrow([(bd + 40, y2 - 4), (bd + 40, y1 + h1 + 4)], "更新", bd + 72, y1 + h1 + 26, ORG, dash=True)                 # 密度控制 → 2D 高斯

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/流程圖_v8"); a = ap.parse_args()
    build()
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">' + "".join(out) + "</svg>")
    open(a.out + ".svg", "w", encoding="utf-8").write(svg)
    subprocess.run(["rsvg-convert", "-d", "300", "-p", "300", "-o", a.out + ".png", a.out + ".svg"], check=True)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", a.out + ".pdf", a.out + ".svg"], check=True)
    print("->", a.out + ".{svg,png,pdf}")

if __name__ == "__main__":
    main()
