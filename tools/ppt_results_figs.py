"""PPT 結果投影片（Slide 12，定性對比）三組圖（12-07 使用者「幫我作這三張圖」）。
一張投影片三組並排 => 每組一張直式白卡（投影片座標 600x800 的 2 倍、透明背景）：
  上：整張視角（我們的算繪／法向）＋紅框標出放大區；下：同一個紅框裡 CityGaussianV2 vs 我們。
  stack 版（海岸用）：上下兩張整張視角（CityGaussianV2／我們），紅框標出浮塊區。
素材＝lab tools/probe/render_compare_1207.py 的輸出（logs/cmp1207 下載到 --src）：<視角>_<citygs|ours>_<rgb|nrm>.jpg、<視角>_gt.jpg。
兩個模型都用同一支光柵器、同一個測試視角（MatrixCity 741 幀測試集，訓練沒用過）；海岸是影片路線上的同一幀。
用法：python tools/ppt_results_figs.py --src outputs/lab/cmp1207 [--out 紀錄/海報圖/PPT結果圖]"""
import argparse, base64, io, os, subprocess
import numpy as np
from PIL import Image

W, H = 600, 800
FONT = "Noto Sans CJK TC"
NAVY, TXT, SUB, ORG, LINE, RED = "#1F4E79", "#1F3B57", "#4A6178", "#C2611F", "#C5D6E6", "#D62828"

# 每組：標題、視角、圖種（rgb／nrm）、放大框（原圖像素 x, y, 邊長；正方形）、版型
GROUPS = [   # 12-07 挑法：A 用整幀贏幅接近中位數的視角（0534：+0.82 dB，全部 741 幀中位 +0.81），放大框＝該幀裡兩邊差最多的區域
    dict(key="A_建築與道路", title="A｜建築與道路細節", view="0534", kind="rgb", box=(420, 590, 300), layout="zoom"),
    # B：12-07 改用 F1 精確度點雲（tools/probe/precision_view_1207.py）。法向圖不採用：陸地上 CityGS 的屋頂／路面法向比我們平滑，
    #   對 CityGS 的地下層我們也沒有比較少（剖面 b1 10.3 vs 4.0 km），F1 贏在網格表面離真實表面近（P .608 vs .477）。
    dict(key="B_表面幾何", title="B｜表面幾何", view="0534", kind="prec", box=(0, 0, 0), layout="stack", cw=500,
         legend=[("#D2D5DA", "貼在真實表面上"), ("#D9481C", "偏離真實表面（> 0.65 m）")]),
    dict(key="C_濱海區域", title="C｜濱海區域", view="coast0480", kind="rgb", box=(40, 20, 1), bw=1100, bh=500, layout="stack"),
]

class Fig:
    def __init__(self): self.o = []
    def add(self, s): self.o.append(s)
    def text(self, x, y, s, size=26, fill=TXT, weight=400, anchor="middle"):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>')
    def rect(self, x, y, w, h, stroke=RED, sw=4, fill="none", rx=0):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def img(self, x, y, w, h, im, border=LINE):
        im = im.convert("RGB").resize((round(w * 3), round(h * 3)), Image.LANCZOS)   # 嵌 3 倍像素，輸出 2 倍時仍清楚
        b = io.BytesIO(); im.save(b, "JPEG", quality=93)
        self.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" href="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}"/>')
        if border: self.rect(x, y, w, h, border, 2)
    def card(self, title):
        self.add(f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="20" fill="#FFFFFF" fill-opacity="0.95" stroke="{LINE}" stroke-width="2"/>')
        self.text(W / 2, 54, title, 34, NAVY, 700)
    def save(self, path):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">' + "".join(self.o) + "</svg>"
        open(path + ".svg", "w", encoding="utf-8").write(svg)
        subprocess.run(["rsvg-convert", "-z", "2", "-o", path + ".png", path + ".svg"], check=True); print("->", path + ".png")

def clay(im):
    """法向圖（世界座標，0.5n+0.5，空白處白底）=> 灰階光影，像黏土模型（同流程圖「表面幾何」小圖，tools/poster_thumbs_v5.py §8）。"""
    n = np.asarray(im.convert("RGB")).astype(np.float32) / 127.5 - 1
    l = np.array([0.35, -0.45, 0.82]); l /= np.linalg.norm(l)
    sh = np.clip((n * l).sum(-1), 0, 1); bg = np.abs(n).sum(-1) > 2.9
    g = 40 + 205 * sh; g[bg] = 250
    return Image.fromarray(np.stack([g * 0.98, g * 0.99, g], -1).clip(0, 255).astype(np.uint8))

def fit16x9(im):
    a = 16 / 9; tw = min(im.width, round(im.height * a)); th = min(im.height, round(im.width / a))
    l, t = (im.width - tw) // 2, (im.height - th) // 2; return im.crop((l, t, l + tw, t + th)), l, t

def build(g, src, out):
    f = Fig(); f.card(g["title"])
    ext = "png" if g["kind"] == "prec" else "jpg"
    ld = lambda m: (clay if g["kind"] == "nrm" else (lambda x: x))(Image.open(f"{src}/{g['view']}_{m}_{g['kind']}.{ext}"))
    cg, ours = ld("citygs"), ld("ours")
    bx, by, bs = g["box"]
    if g["layout"] == "zoom":
        ctx, l, t = fit16x9(ours); cw, ch = 568, 319.5; s = cw / ctx.width
        f.img(16, 80, cw, ch, ctx); f.rect(16 + (bx - l) * s, 80 + (by - t) * s, bs * s, bs * s)
        y = 80 + ch + 22; zs = 276
        for k, (im, lab, col, wt) in enumerate(((cg, "CityGaussianV2", TXT, 700), (ours, "我們", ORG, 700))):
            x = 16 + k * (zs + 16)
            f.img(x, y, zs, zs, im.crop((bx, by, bx + bs, by + bs)), border=None); f.rect(x, y, zs, zs, RED, 4)
            f.text(x + zs / 2, y + zs + 40, lab, 28, col, wt)
    else:   # stack：上下兩張整張視角，紅框同一位置
        for k, (im, lab, col) in enumerate(((cg, "CityGaussianV2", TXT), (ours, "我們", ORG))):
            ctx, l, t = fit16x9(im); cw = g.get("cw", 540); ch = cw * 9 / 16; x0 = (W - cw) / 2; s = cw / ctx.width; y = 80 + k * (ch + 52)
            f.img(x0, y, cw, ch, ctx)
            if bs: f.rect(x0 + (bx - l) * s, y + (by - t) * s, (g.get("bw") or bs) * s, (g.get("bh") or bs) * s)
            f.text(W / 2, y + ch + 36, lab, 28, col, 700)
    if g.get("legend"):   # 圖例：一行，置中
        items = g["legend"]; widths = [26 + 12 + sum(21 if ord(ch) > 127 else 11.5 for ch in t) for _, t in items]; x = (W - sum(widths) - 28 * (len(items) - 1)) / 2; ly = H - 28
        for (c, t), wd in zip(items, widths):
            f.add(f'<rect x="{x:.1f}" y="{ly - 19}" width="26" height="20" rx="4" fill="{c}" stroke="{LINE}" stroke-width="1"/>')
            f.text(x + 38, ly, t, 21, SUB, 400, "start"); x += wd + 28
    f.save(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="outputs/lab/cmp1207"); ap.add_argument("--out", default="紀錄/海報圖/PPT結果圖")
    ap.add_argument("--only", nargs="*"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for g in GROUPS:
        if not a.only or g["key"][0] in a.only: build(g, a.src, f"{a.out}/{g['key']}")

if __name__ == "__main__":
    main()
