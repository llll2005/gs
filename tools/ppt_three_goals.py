"""PPT「三大技術主軸」圖（12-07 使用者：把三大目標做成圖直接放上 PPT；投影片 1920x1080，放在「三大技術主軸：」下方）。
三張卡片：上面是目標＋一個關鍵數字，下面是疊起來的機制條（多個機制疊加達成這個目標）；橘字＝本研究提出或改良。
透明背景 PNG（投影片底色是漸層），尺寸＝投影片座標 1740x540 的 2 倍。數字等最終版定了改 GOALS 再跑一次。
用法：python tools/ppt_three_goals.py [--out 紀錄/海報圖/PPT_三大主軸]"""
import argparse, subprocess

W, H = 1740, 540
FONT = "Noto Sans CJK TC"
NAVY, TXT, ORG, LINE = "#1F4E79", "#1F3B57", "#C2611F", "#C5D6E6"

# (目標, 關鍵數字, 數字說明, [(機制, 是否本研究提出或改良), ...])  ——每格一個數字（最終＝fs1207_final：峰值 3.11 GB、任務 1.26 h＝71.2/1.26≈56 倍、F1 .7094）
GOALS = [
    ("低顯存", "3.1 GB", "訓練峰值（目標 < 6 GB）",
     [("顆數上限依 SfM 分配", True), ("每顆參數 58 → 20", True), ("依貢獻剪枝、合併相近的", True), ("刪掉沒被看到的", True)]),
    ("訓練快", "56 倍", "比 CityGS 同卡快（1.26 小時）",
     [("不先訓練粗模型", True), ("三段低解析度", True), ("幾何項隔步、半解析度", True), ("提前終止、反向跳過", True)]),
    ("幾何準、海面乾淨", "F1 0.71", "表面幾何（CityGS 0.60）",
     [("SfM 校正深度", True), ("逐貢獻深度上限", True), ("鄰域平面", True), ("海面錨定＋浮塊收回", True)]),
]

out = []
def add(s): out.append(s)
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def text(x, y, s, size, fill, weight=400, anchor="middle"):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')

def build():
    gap = 40; cw = (W - 2 * gap) / 3; head = 170; bh = 60; bg = 22
    for k, (goal, num, sub, mech) in enumerate(GOALS):
        x = k * (cw + gap)
        add(f'<rect x="{x:.1f}" y="2" width="{cw:.1f}" height="{H - 4}" rx="18" fill="#FFFFFF" fill-opacity="0.93" stroke="{LINE}" stroke-width="2"/>')
        add(f'<path d="M{x:.1f},{20} a18,18 0 0 1 18,-18 h{cw - 36:.1f} a18,18 0 0 1 18,18 v{head - 20} h{-cw:.1f} z" fill="{NAVY}"/>')
        text(x + cw / 2, 56, goal, 36, "#FFFFFF", 700)
        text(x + cw / 2, 118, num, 54, "#FFD8B8", 700)
        text(x + cw / 2, 154, sub, 22, "#DCE8F3", 400)
        # 疊起來的機制條：由下往上疊（最下面一條最寬），表示「一層一層加上去」
        y0 = head + 24
        for j, (m, ours) in enumerate(mech):
            inset = 18 + (len(mech) - 1 - j) * 10            # 越上面越窄一點 => 堆疊的樣子
            bx, bw_ = x + inset, cw - 2 * inset; by = y0 + j * (bh + bg)
            add(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_:.1f}" height="{bh}" rx="12" fill="{"#FCEFE4" if ours else "#EEF3F8"}" stroke="{ORG if ours else NAVY}" stroke-width="2.5"/>')
            text(x + cw / 2, by + bh / 2 + 11, m, 30, ORG if ours else TXT, 700 if ours else 400)
            if j < len(mech) - 1:
                text(x + cw / 2, by + bh + bg / 2 + 8, "＋", 22, NAVY, 700)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="紀錄/海報圖/PPT_三大主軸"); a = ap.parse_args()
    build()
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">' + "".join(out) + "</svg>"
    open(a.out + ".svg", "w", encoding="utf-8").write(svg)
    subprocess.run(["rsvg-convert", "-z", "2", "-o", a.out + ".png", a.out + ".svg"], check=True)   # 透明背景、2 倍解析度
    print("->", a.out + ".{svg,png}")

if __name__ == "__main__":
    main()
