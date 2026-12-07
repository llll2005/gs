"""PPT 圖表（12-07 使用者：圖示太少、想放存儲構成／訓練時間占比等數據）。白卡、深藍＝對照／一般、橘＝我們；透明背景，投影片座標 860x620 的 2 倍。
數字出處（都在紀錄裡）：
  時間：CityGS 同卡 71.2 h＝粗模型 3.54＋分塊 67.65（現行方法.md 表）；我們 fs1207_final run_summary：啟動 300.5 s、純訓練 4,194.8 s、存檔 10.9 s、任務 4,538.7 s；
        資料前處理 12-05 實測 6,000 s（實驗分析/46：第 1 步 1,894、2～6 步 1,586、平面深度 1,477、海面 v2／水體 341、海面 v9 337、海面起點 365）。
  顯存：CityGS 同卡每塊 12～21 GB（現行方法.md）；我們每塊峰值 fs1206_cl3 2.23（150 萬）、fs1207_h14c18／h16c18 2.70／2.69（180 萬）、fs1207_final 3.11（210 萬）。
  存儲：2DGS 每顆參數 58 個 float（位置 3、旋轉 4、尺度 2、不透明度 1、SH 3 階 48），我們 20 個；訓練時每個參數另有梯度 1＋Adam 兩個動量 => x4。
  消融：現行方法.md §10.0（12-04，b1／b4／b2，拿掉一項重訓該塊）。
  取捨：fs1207_h14c18 28.072／.7032、h16c18 28.102／.7077、final 28.139／.7094；純訓練 0.98／1.11／1.17 h。
用法：python tools/ppt_charts.py [--out 紀錄/海報圖/PPT圖表]"""
import argparse, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

def _tc_fonts():
    """matplotlib 不能選 .ttc 裡的第幾個字面（預設拿到 JP 字形）=> 第一次把 Noto Sans CJK TC 抽成獨立 .otf 放在 ~/.cache/citygs_fonts。"""
    import matplotlib.font_manager as fm
    d = os.path.expanduser("~/.cache/citygs_fonts"); os.makedirs(d, exist_ok=True)
    for w in ("Regular", "Bold"):
        p = f"{d}/NotoSansCJKtc-{w}.otf"
        if not os.path.exists(p):
            from fontTools.ttLib import TTCollection
            for f in TTCollection(f"/usr/share/fonts/noto-cjk/NotoSansCJK-{w}.ttc").fonts:
                if f["name"].getDebugName(1).startswith("Noto Sans CJK TC"): f.save(p); break
        fm.fontManager.addfont(p)
    plt.rcParams["font.family"] = ["Noto Sans CJK TC"]; plt.rcParams["axes.unicode_minus"] = False
_tc_fonts()
NAVY, TXT, SUB, ORG, LORG, GRID, PALE = "#1F4E79", "#1F3B57", "#4A6178", "#C2611F", "#E8A06A", "#D9E2EC", "#9DB4CC"
W, H, DPI = 8.6, 6.2, 200          # 860x620 投影片座標 => 1720x1240 px（2 倍）

def card(title):
    fig = plt.figure(figsize=(W, H), dpi=DPI); fig.patch.set_alpha(0)
    fig.add_artist(FancyBboxPatch((0.004, 0.004), 0.992, 0.992, boxstyle="round,pad=0,rounding_size=0.03", transform=fig.transFigure,
                                  facecolor="white", alpha=0.95, edgecolor="#C5D6E6", linewidth=1.5, zorder=-10))
    fig.text(0.5, 0.92, title, ha="center", va="center", fontsize=23, color=NAVY, fontweight="bold"); return fig

def clean(ax, grid_axis="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#9AA8B6")
    ax.tick_params(colors=TXT, labelsize=15); ax.grid(axis=grid_axis, color=GRID, lw=1); ax.set_axisbelow(True)

def save(fig, path):
    fig.savefig(path, transparent=True); plt.close(fig); print("->", path)

# 1 訓練時間：同一張 RTX 3090
def time_compare(out):
    fig = card("訓練時間（同一張 RTX 3090）"); ax = fig.add_axes([0.27, 0.3, 0.63, 0.5])
    rows = [("CityGaussianV2", [(3.54, PALE, ""), (67.65, NAVY, "分塊訓練 67.7 h")]),
            ("我們", [(0.08, LORG, ""), (1.17, ORG, ""), (0.01, ORG, "")])]          # 任務 4,538.7 s＝1.26 h（啟動 300.5＋純訓練 4,194.8＋存檔與其他）
    for i, (lab, segs) in enumerate(rows):
        x = 0
        for v, c, t in segs:
            ax.barh(i, v, left=x, color=c, height=0.55, edgecolor="white", lw=1.5)
            if t: ax.text(x + v / 2, i, t, ha="center", va="center", color="white" if c == NAVY else TXT, fontsize=15, fontweight="bold")
            x += v
        ax.text(x + 1.2, i, f"{x:.1f} h" if x > 10 else f"{x:.2f} h", va="center", fontsize=19, color=ORG if i else TXT, fontweight="bold")
    ax.set_yticks([0, 1], [r[0] for r in rows], fontsize=18); ax.get_yticklabels()[1].set_color(ORG); ax.get_yticklabels()[1].set_fontweight("bold")
    ax.annotate("粗模型 3.5 h", (1.8, -0.3), xytext=(1.8, -0.52), ha="left", fontsize=14, color=SUB, annotation_clip=False)
    ax.invert_yaxis(); ax.set_xlim(0, 82); ax.set_xlabel("小時", fontsize=15, color=SUB); clean(ax)
    fig.text(0.5, 0.12, "快約 56 倍（都不含資料前處理）", ha="center", fontsize=20, color=ORG, fontweight="bold")
    save(fig, out)

# 2 我們整條流程的時間占比
def time_share(out):
    fig = card("我們整條流程的時間（共 2.93 小時）"); ax = fig.add_axes([0.07, 0.36, 0.86, 0.34])
    segs = [(1894, "#7F9DBB", "單目深度＋影像快取"), (1586, "#5D84AA", "深度校正、分塊、遮罩"), (2520, NAVY, "海面（平面深度、海面物件、起點）"),
            (300.5, LORG, "啟動讀檔"), (4194.8, ORG, "純訓練（16 塊）"), (10.9, ORG, "")]
    tot = sum(s[0] for s in segs); x = 0
    for v, c, t in segs:
        ax.barh(0, v / 3600, left=x, color=c, height=0.6, edgecolor="white", lw=2)
        if v / tot > 0.08: ax.text(x + v / 7200, 0, f"{v / 3600:.2f} h", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
        x += v / 3600
    ax.set_xlim(0, x); ax.set_ylim(-0.45, 0.45); ax.axis("off")
    ax.annotate("", xy=(0, 0.62), xytext=(6000 / 3600, 0.62), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=2), annotation_clip=False)
    ax.text(6000 / 7200, 0.78, "資料前處理 1.67 h（做一次）", ha="center", fontsize=17, color=NAVY, fontweight="bold")
    ax.annotate("", xy=(6000 / 3600, 0.62), xytext=(x, 0.62), arrowprops=dict(arrowstyle="<->", color=ORG, lw=2), annotation_clip=False)
    ax.text((6000 / 3600 + x) / 2, 0.78, "訓練 1.26 h", ha="center", fontsize=17, color=ORG, fontweight="bold")
    # 圖例（兩欄）
    items = [s for s in segs if s[2]]
    for k, (v, c, t) in enumerate(items):
        cx, cy = 0.09 + (k // 3) * 0.47, 0.27 - (k % 3) * 0.075
        fig.add_artist(plt.Rectangle((cx, cy - 0.018), 0.025, 0.036, color=c, transform=fig.transFigure))
        fig.text(cx + 0.035, cy, t, va="center", fontsize=15, color=TXT)
    save(fig, out)

# 3 訓練顯存：每塊峰值
def vram(out):
    fig = card("訓練顯存（每塊峰值）"); ax = fig.add_axes([0.14, 0.17, 0.8, 0.63])
    ax.bar(0, 21 - 12, bottom=12, width=0.5, color=PALE, edgecolor=NAVY, lw=2); ax.text(0, 21.6, "12～21 GB", ha="center", fontsize=18, color=TXT, fontweight="bold")
    ax.bar(1, 3.11, width=0.5, color=ORG); ax.text(1, 3.7, "3.1 GB", ha="center", fontsize=20, color=ORG, fontweight="bold")
    for y, t in ((24, "RTX 3090（24 GB）"), (6, "筆電 RTX 4050（6 GB）")):
        ax.axhline(y, color=SUB, ls="--", lw=1.5); ax.text(1.42, y + 0.4, t, ha="right", fontsize=14, color=SUB)
    ax.set_xticks([0, 1], ["CityGaussianV2", "我們"], fontsize=18); ax.get_xticklabels()[1].set_color(ORG); ax.get_xticklabels()[1].set_fontweight("bold")
    ax.set_ylim(0, 26); ax.set_xlim(-0.5, 1.5); ax.set_ylabel("GB", fontsize=15, color=SUB); clean(ax, "y")
    save(fig, out)

# 4 存儲構成：每顆高斯訓練時要存的東西
def storage(out):
    fig = card("每顆高斯訓練時要存的資料"); ax = fig.add_axes([0.2, 0.3, 0.72, 0.48])
    rows = [("一般 2DGS", 58), ("我們", 20)]
    parts = [("參數", 1, NAVY), ("梯度", 1, "#5D84AA"), ("Adam 兩個動量", 2, PALE)]
    for i, (lab, n) in enumerate(rows):
        x = 0
        for t, m, c in parts:
            v = n * m * 4; ax.barh(i, v, left=x, color=(c if i == 0 else {NAVY: ORG, "#5D84AA": LORG, PALE: "#F4CDAE"}[c]), height=0.55, edgecolor="white", lw=1.5)
            if i == 0: ax.text(x + v / 2, i, t, ha="center", va="center", fontsize=15, color="white" if c != PALE else TXT, fontweight="bold")
            x += v
        ax.text(x + 15, i, f"{x} B", va="center", fontsize=20, color=ORG if i else TXT, fontweight="bold")
    ax.set_yticks([0, 1], [r[0] for r in rows], fontsize=18); ax.get_yticklabels()[1].set_color(ORG); ax.get_yticklabels()[1].set_fontweight("bold")
    ax.invert_yaxis(); ax.set_xlim(0, 1120); ax.set_xlabel("位元組／顆", fontsize=15, color=SUB); clean(ax)
    fig.text(0.5, 0.12, "參數 58 → 20 個，訓練狀態少約三分之二", ha="center", fontsize=19, color=ORG, fontweight="bold")
    save(fig, out)

# 5 消融：地下層（三塊平均）
def ablation(out):
    fig = card("拿掉一項機制後的地下層"); ax = fig.add_axes([0.32, 0.12, 0.6, 0.68])
    base = (2.13 + 1.74 + 1.75) / 3
    rows = [("完整方法", base), ("拿掉逐貢獻深度上限", (6.26 + 5.33 + 3.42) / 3), ("拿掉三段低解析度", (4.43 + 3.98 + 3.51) / 3),
            ("拿掉「只補前面」", (4.26 + 3.49 + 4.08) / 3), ("拿掉鄰域平面", (3.09 + 2.56 + 2.72) / 3)]
    for i, (lab, v) in enumerate(rows):
        ax.barh(i, v, color=ORG if i == 0 else NAVY, height=0.6)
        ax.text(v + 0.08, i, f"{v:.1f} 層" + ("" if i == 0 else f"（x{v / base:.1f}）"), va="center", fontsize=16, color=ORG if i == 0 else TXT, fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=16); ax.get_yticklabels()[0].set_color(ORG); ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis(); ax.set_xlim(0, 6.6); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); clean(ax); ax.grid(False)
    fig.text(0.5, 0.05, "地下層＝地面下方的面元覆蓋（層數；三塊平均，12-04 消融）", ha="center", fontsize=13, color=SUB)
    save(fig, out)

# 6 時間與畫質的取捨（取代 Slide 17 的圖；顯存數字改成實測）
def tradeoff(out):
    fig = card("步數與顆數：時間換畫質"); ax = fig.add_axes([0.14, 0.2, 0.74, 0.6])
    pts = [("14k 步、180 萬", 0.98, 28.072, 0.7032, "2.7 GB"), ("16k 步、180 萬", 1.11, 28.102, 0.7077, "2.7 GB"), ("16k 步、210 萬", 1.17, 28.139, 0.7094, "3.1 GB")]
    xs = [p[1] for p in pts]; ax.plot(xs, [p[2] for p in pts], "-o", color=NAVY, lw=2.5, ms=9)
    for k, (lab, x, y, f1, vr) in enumerate(pts):
        last = k == len(pts) - 1
        ax.plot(x, y, "o", ms=14 if last else 9, color=ORG if last else NAVY, zorder=5)
        off, ha = [((0, -78), "center"), ((14, -84), "left"), ((-16, 14), "right")][k]
        ax.annotate(f"{lab}\nPSNR {y:.2f}・F1 {f1:.3f}\n峰值 {vr}", (x, y), xytext=off, textcoords="offset points",
                    ha=ha, fontsize=13, color=ORG if last else TXT, fontweight="bold" if last else "normal")
    ax.set_xlim(0.92, 1.23); ax.set_ylim(28.0, 28.18); ax.set_yticks([28.00, 28.05, 28.10, 28.15], ["28.00", "28.05", "28.10", "28.15"]); ax.set_xlabel("純訓練時間（小時，16 塊）", fontsize=15, color=SUB); ax.set_ylabel("PSNR（dB）", fontsize=15, color=SUB)
    clean(ax, "both"); fig.text(0.5, 0.06, "橘點＝最終採用", ha="center", fontsize=14, color=ORG)
    save(fig, out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/PPT圖表"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    time_compare(f"{a.out}/1_訓練時間.png"); time_share(f"{a.out}/2_流程時間占比.png"); vram(f"{a.out}/3_訓練顯存.png")
    storage(f"{a.out}/4_存儲構成.png"); ablation(f"{a.out}/5_消融_地下層.png"); tradeoff(f"{a.out}/6_時間畫質取捨.png")

if __name__ == "__main__":
    main()
