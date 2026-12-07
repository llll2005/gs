"""PPT 消融對比圖（12-07 使用者「有無深度上限的地下層剖面圖」「有無海面機制的同視角對比圖」）。卡片尺寸同 tools/ppt_method_figs.py（860x620 的 2 倍、透明背景）。
海面：12-04 消融 st1204_nosea（拿掉整套海面機制）vs 同底完整方法 fs1130_nol2，第 1 塊、同一視角（lab 算繪 紀錄/海報圖/素材/lab_seaabl_b4.png（12-07 改用第 4 塊：第 2、3 列最清楚）：
      3 列 x 2 欄，每格 1600x932＝32 px 標頭＋1600x900；左欄完整方法、右欄拿掉海面）。
剖面：lab tools/probe/section_1207.py 的 npz（st1204_nocap vs fs1130_nol2，同一塊同一條垂直剖面＋MatrixCity 真實點雲）。
用法：python tools/ppt_ablation_figs.py [--sec logs/section1207_b4.npz --slab 2 --x0 .. --x1 ..]"""
import argparse, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "tools")
from ppt_method_figs import Fig, W, H, NAVY, TXT, SUB, ORG, LINE, RED

OUT = "紀錄/海報圖/PPT方法圖"

def fig_sea(out):
    f = Fig(); f.card("有無海面機制：同一塊、同一視角")
    sheet = Image.open("紀錄/海報圖/素材/lab_seaabl_b4.png").convert("RGB"); tw, rh = 1600, sheet.height / 3
    tile = lambda r, c: sheet.crop((c * tw, round(r * rh + (rh - 900)), (c + 1) * tw, round(r * rh + rh)))
    iw, ih, gap = 380, 213.75, 24; x0 = (W - 2 * iw - gap) / 2
    for c, (lab, col, src) in enumerate((("拿掉海面機制", TXT, 1), ("完整方法", ORG, 0))):
        x = x0 + c * (iw + gap); f.text(x + iw / 2, 112, lab, 28, col, 700)
        for r, row in enumerate((1, 2)):
            f.img(x, 132 + r * (ih + 14), iw, ih, tile(row, src))
    f.text(W / 2, H - 22, "兩個模型只差海面機制（12-04 消融，第 4 塊）", 20, SUB)
    f.save(out)

def ground_surface(gt, x, binw=0.002, wall=0.01, gmax=0.05):
    """真實表面高度＝每個 0.2 m 寬 x 格裡真實點雲的最高點（從上往下看到的那層），沒點的格內插；
    回傳 (表面高度, 是否街道地面區)：前後 1 m 內表面都低於 5 m 才算地面區（牆邊、屋頂下不判地下，避免把立面算成地下）。"""
    from scipy.ndimage import maximum_filter1d
    lo = min(gt[:, 0].min(), x.min()) - 0.02; k = ((gt[:, 0] - lo) / binw).astype(int); top = np.full(k.max() + 20, np.nan)
    np.fmax.at(top, k, gt[:, 1]); c = lo + (np.arange(len(top)) + 0.5) * binw; ok = ~np.isnan(top)
    t = np.interp(c, c[ok], top[ok]); near = maximum_filter1d(t, size=int(2 * wall / binw) + 1)
    xi = np.clip(((x - lo) / binw).astype(int), 0, len(t) - 1); return t[xi], near[xi] < gmax

def fig_section(out, npz, slab, x0, x1, zlo, zhi, under=0.005):
    """畫面元圓盤（2σ）與剖面平面的交線；交線中點在街道地面區、而且低於真實表面 0.5 m 以上 => 橘紅（地下層）。"""
    d = np.load(npz); gt = d[f"s{slab}_gt"]
    f = Fig(); f.card("有無深度上限：同一條垂直剖面")
    pw = 800; ph = pw * (zhi - zlo) / (x1 - x0); px = 30; sc = pw / (x1 - x0); stats = {}
    for r, (lab, key, col) in enumerate((("拿掉深度上限", "nocap", TXT), ("完整方法", "full", ORG))):
        py = 104 + r * (ph + 54); f.text(px, py - 10, lab, 26, col, 700, "start")
        f.add(f'<rect x="{px}" y="{py:.1f}" width="{pw}" height="{ph:.1f}" fill="#F7F9FB" stroke="{LINE}" stroke-width="2"/>')
        f.add(f'<clipPath id="c{r}"><rect x="{px}" y="{py:.1f}" width="{pw}" height="{ph:.1f}"/></clipPath><g clip-path="url(#c{r})">')
        T = lambda x, z: (px + (x - x0) * sc, py + (zhi - z) * sc)
        C = d[f"c{slab}_{key}"]; mx = (C[:, 0] + C[:, 2]) / 2; mz = (C[:, 1] + C[:, 3]) / 2
        C = C[(np.maximum(C[:, 0], C[:, 2]) > x0) & (np.minimum(C[:, 0], C[:, 2]) < x1)]; mx = (C[:, 0] + C[:, 2]) / 2; mz = (C[:, 1] + C[:, 3]) / 2
        sz, gnd = ground_surface(gt, mx); below = gnd & (mz < sz - under)
        ln = np.hypot(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1]); stats[key] = (round(float((C[below, 4] * ln[below]).sum() * 100)), round(float((C[gnd & ~below, 4] * ln[gnd & ~below]).sum() * 100)))
        for b, cl, sw in ((False, NAVY, 2.2), (True, "#D9481C", 3.0)):
            segs = []
            for xa, za, xb, zb, o in C[below == b]:
                (ax, ay), (bx, by) = T(xa, za), T(xb, zb)
                segs.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke-opacity="{0.2 + 0.75 * o:.2f}"/>')
            f.add(f'<g stroke="{cl}" stroke-width="{sw}" stroke-linecap="round">' + "".join(segs) + "</g>")
        g = gt[(gt[:, 0] > x0) & (gt[:, 0] < x1) & (gt[:, 1] > zlo) & (gt[:, 1] < zhi)]
        f.add(f'<g fill="#5E6B78">' + "".join(f'<circle cx="{T(*q)[0]:.1f}" cy="{T(*q)[1]:.1f}" r="1.5"/>' for q in g[::max(1, len(g) // 4000)]) + "</g>")
        f.add("</g>")
    ly = H - 26
    f.add(f'<circle cx="40" cy="{ly - 7}" r="5" fill="#5E6B78"/>'); f.text(52, ly, "真實表面", 21, SUB, 400, "start")
    f.add(f'<line x1="160" y1="{ly - 7}" x2="190" y2="{ly - 7}" stroke="{NAVY}" stroke-width="4" stroke-linecap="round"/>'); f.text(198, ly, "高斯面元", 21, SUB, 400, "start")
    f.add(f'<line x1="300" y1="{ly - 7}" x2="330" y2="{ly - 7}" stroke="#D9481C" stroke-width="4" stroke-linecap="round"/>'); f.text(338, ly, "藏在地面下方（地下層）", 21, "#D9481C", 700, "start")
    f.add(f'<line x1="{W - 40 - 0.1 * sc:.1f}" y1="{ly - 7}" x2="{W - 40}" y2="{ly - 7}" stroke="{TXT}" stroke-width="4"/>'); f.text(W - 40 - 0.05 * sc, ly - 16, "10 m", 20, TXT, 700)
    f.save(out); print("  地面區 Σ不透明度x交線長（m）：(地下, 貼地與地上)", stats)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--sec"); ap.add_argument("--slab", type=int, default=2)
    for k in ("x0", "x1", "zlo", "zhi"): ap.add_argument(f"--{k}", type=float)
    a = ap.parse_args()
    if not a.only or "sea" in a.only: fig_sea(f"{OUT}/S8_3_海面消融")
    if a.sec and (not a.only or "sec" in a.only):
        fig_section(f"{OUT}/S8_4_地下層剖面", a.sec, a.slab, a.x0, a.x1, a.zlo, a.zhi)

if __name__ == "__main__":
    main()
