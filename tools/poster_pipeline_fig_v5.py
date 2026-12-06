"""海報流程圖 v5（12-06 教授意見：圖裡的字太小太雜、有些字根本不用放、圖太像 AI 做的；使用者：機制都要寫到）。

規則：
- 尺寸＝海報中間空白區 1681 x 741 pt（約 59 x 26 cm）；字級以 pt 計＝印出來的大小：區塊標題 32、機制 24（最小）、圖說 20。
- 圖上不放任何數字（使用者 11-25「流程圖只寫機制不放數據」）；每個機制只寫短名稱。
- 每格放我們真實的資料／結果小圖（tools/poster_thumbs_v5.py 產生，紀錄/海報圖/素材/），不畫圖示。
- 只用深藍＋橘：橘字＝與 CityGaussianV2 不同的設計（使用者 11-25）；「渲染」一律寫「算繪」。
用法：python tools/poster_pipeline_fig_v5.py [--out 紀錄/海報圖/流程圖_v5]  => .svg／.png（300 dpi）／.pdf
機制清單改這裡的 PANELS（最終配方定了再加：反向截斷、步數、起點）。
"""
import argparse, base64, io, subprocess
from PIL import Image

W, H = 1681, 741
FONT = "Noto Sans CJK TC"
NAVY, TXT, SUB, ORG, LINE, PANEL = "#1F4E79", "#1F3B57", "#4A6178", "#C2611F", "#C5D6E6", "#F4F8FC"
M = 18            # 外框邊距
GAP = 16          # 欄間距（放箭頭）
HEAD = 50         # 區塊標題列高
FS_T, FS_M, FS_C = 32, 24, 20   # 標題／機制／圖說字級（pt）
LH = 33           # 機制行高
SRC = "紀錄/海報圖/素材"

out = []
def add(s): out.append(s)
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def text(x, y, s, size=FS_M, fill=TXT, weight=400, anchor="start"):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')
def img(x, y, w, name, crop=None, border=True, aspect=None):
    im = Image.open(f"{SRC}/{name}").convert("RGB")
    if crop: im = im.crop(crop)
    if aspect:   # 置中裁成 寬/高＝aspect
        tw = min(im.width, round(im.height * aspect)); th = min(im.height, round(im.width / aspect))
        l, t = (im.width - tw) // 2, (im.height - th) // 2; im = im.crop((l, t, l + tw, t + th))
    h = w * im.height / im.width
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" '
        f'href="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}"/>')
    if border: add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
    return h
def panel(x, w, title):
    add(f'<rect x="{x}" y="{M}" width="{w}" height="{H - 2 * M}" rx="10" fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>')
    add(f'<path d="M{x},{M + 10} a10,10 0 0 1 10,-10 h{w - 20} a10,10 0 0 1 10,10 v{HEAD - 10} h{-w} z" fill="{NAVY}"/>')
    text(x + w / 2, M + HEAD / 2 + FS_T * 0.36, title, FS_T, "#FFFFFF", 700, "middle")
def items(x, y, lst, size=FS_M):
    """lst：(文字, 是否我們的設計)；我們的＝橘字粗體。回傳下一行的 y。"""
    for s, ours in lst:
        add(f'<circle cx="{x + 5:.1f}" cy="{y - size * 0.34:.1f}" r="4" fill="{ORG if ours else TXT}"/>')
        text(x + 16, y, s, size, ORG if ours else TXT, 700 if ours else 400)
        y += LH
    return y
def arrow(x):
    cy = H / 2
    add(f'<path d="M{x + 3},{cy - 22} L{x + GAP - 3},{cy} L{x + 3},{cy + 22}" fill="none" stroke="{NAVY}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
def caption(x, y, s, w): text(x + w / 2, y, s, FS_C, SUB, 400, "middle")

# ── 欄寬 ──
COLS = [("輸入", 200), ("幾何先驗", 283), ("海面", 243), ("分塊訓練", 645), ("合併輸出", 210)]
xs = []; x = M
for _, w in COLS: xs.append(x); x += w + GAP
assert x - GAP + M <= W + 1, x

def build():
    add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
    for (t, w), x in zip(COLS, xs): panel(x, w, t)
    for k in range(len(COLS) - 1): arrow(xs[k] + COLS[k][1])
    top = M + HEAD + 14

    # 1 輸入
    x, w = xs[0], COLS[0][1]; iw = w - 24
    h1 = img(x + 12, top, iw, "input_sfm.png", aspect=4 / 3); caption(x + 12, top + h1 + 24, "照片＋SfM 點", iw)
    y2 = top + h1 + 38
    h2 = img(x + 12, y2, iw, "depth_mono.png", aspect=4 / 3); caption(x + 12, y2 + h2 + 24, "單目深度", iw)
    items(x + 12, y2 + h2 + 70, [("空拍影像", False), ("相機位置", False), ("SfM 稀疏點", False), ("單目深度", False)])

    # 2 幾何先驗
    x, w = xs[1], COLS[1][1]; iw = w - 24
    h1 = img(x + 12, top, iw, "depth_tri.png", aspect=16 / 9); caption(x + 12, top + h1 + 24, "SfM 校正後的深度", iw)
    y2 = top + h1 + 38
    h2 = img(x + 12, y2, iw, "mask.png", aspect=16 / 9); caption(x + 12, y2 + h2 + 24, "塊外遮罩（三區）", iw)
    items(x + 12, y2 + h2 + 70, [("SfM 校正深度", True), ("塊外遮罩三區", True), ("表面起點", True)])

    # 3 海面
    x, w = xs[2], COLS[2][1]; iw = w - 24
    h1 = img(x + 12, top, iw, "sea_citygs.png"); caption(x + 12, top + h1 + 24, "CityGaussianV2", iw)
    y2 = top + h1 + 38
    h2 = img(x + 12, y2, iw, "sea_ours.png"); caption(x + 12, y2 + h2 + 24, "我們", iw)
    items(x + 12, y2 + h2 + 70, [("偵測水體", True), ("海面當成平面", True), ("海面錨定層", True), ("海面深度上限", True), ("浮塊收回", True)])

    # 4 分塊訓練
    x, w = xs[3], COLS[3][1]
    bw = 250; hb = img(x + 14, top, bw, "blocks.png"); caption(x + 14, top + hb + 24, "4×4 分塊（橘框＝一塊）", bw)
    items(x + bw + 34, top + 30, [("4×4 分塊", False), ("顆數依 SfM 分配", True), ("不先訓練粗模型", True),
                                  ("2D 高斯", False), ("顏色只學看得到的方向", True)])
    ys = top + max(hb + 40, 5 * LH + 10) + 26
    sub = [("密度控制", [("MCMC 增生搬家", False), ("往誤差大處增生", True), ("新點長在面內", True), ("最小 1 像素", True),
                     ("刪掉透明的高斯", True), ("依貢獻剪枝", True), ("合併相近的高斯", True), ("刪掉沒被看到的", True)]),
           ("損失", [("L1＋SSIM", False), ("加上 L2", True), ("法向一致", False), ("深度集中", True), ("逐貢獻深度上限", True),
                   ("鄰域平面", True), ("不透明度二元化", True), ("正則只算畫面內", True)]),
           ("加速", [("三段低解析度", True), ("幾何項隔步算", True), ("幾何步半解析度", True), ("高階顏色少更新", True),
                   ("提前終止混合", True), ("跳過空的格子", True), ("數學等價化簡", True)])]
    cw = (w - 28) / 3
    for k, (t, lst) in enumerate(sub):
        cx = x + 14 + k * cw
        add(f'<line x1="{cx + 2}" y1="{ys - 6}" x2="{cx + cw - 12}" y2="{ys - 6}" stroke="{NAVY}" stroke-width="2.5"/>')
        text(cx + 4, ys + 26, t, 27, NAVY, 700)
        items(cx + 4, ys + 26 + 40, lst)

    # 5 合併輸出
    x, w = xs[4], COLS[4][1]; iw = w - 24
    h1 = img(x + 12, top, iw, "render.png", aspect=4 / 3); caption(x + 12, top + h1 + 24, "新視角算繪", iw)
    y2 = top + h1 + 38
    import os
    if os.path.exists(f"{SRC}/normal.png"):
        h2 = img(x + 12, y2, iw, "normal.png", aspect=4 / 3); caption(x + 12, y2 + h2 + 24, "表面幾何", iw)
    else:
        h2 = 0
    items(x + 12, y2 + h2 + 70, [("盒內合併", False), ("新視角影像", False), ("表面幾何", False)])
    # 圖例
    text(xs[4] + COLS[4][1] - 12, H - M - 16, "橘字：與 CityGaussianV2 不同", FS_C, ORG, 700, "end")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/流程圖_v5"); a = ap.parse_args()
    build()
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">' + "".join(out) + "</svg>")
    open(a.out + ".svg", "w", encoding="utf-8").write(svg)
    subprocess.run(["rsvg-convert", "-d", "300", "-p", "300", "-o", a.out + ".png", a.out + ".svg"], check=True)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", a.out + ".pdf", a.out + ".svg"], check=True)
    print("->", a.out + ".{svg,png,pdf}")

if __name__ == "__main__":
    main()
