"""12-06 反向截斷（bwd_wcut）的驗收：讀 check_lean_render.py dump 出來的五個檔，判斷能不能拿去訓練。
  A1、A2＝舊光柵器（tsat1205）跑兩次 => 噪音底（backward 的浮點 atomicAdd 順序本來就不固定）
  B    ＝新光柵器、開關關        => 渲染要逐位元等於 A1、梯度差要在噪音底的 10 倍內
  C2、C5＝新光柵器、門檻 0.002／0.005 => 渲染要逐位元等於 B（forward 沒動）；梯度跟 B 的方向要很接近（餘弦 > 0.95）
全部過 => exit 0（呼叫端據此寫 .verified）。用法：python tools/probe/bwc_verdict_1206.py <dump 目錄>"""
import sys
import torch

D = sys.argv[1]
L = {k: torch.load(f"{D}/{k}.pt", weights_only=False) for k in ("A1", "A2", "B", "C2", "C5")}


def same_render(x, y):
    return all(bool(torch.equal(a, b)) for a, b in zip(L[x]["renders"], L[y]["renders"])) and \
        all(bool(torch.equal(a, b)) for a, b in zip(L[x]["radii"], L[y]["radii"]))


def rel(x, y, k):
    a, b = L[x]["grads"][k].double(), L[y]["grads"][k].double()
    return float((a - b).abs().max()) / max(float(a.abs().max()), 1e-30)


def cos(x, y, k):
    a, b = L[x]["grads"][k].double().flatten(), L[y]["grads"][k].double().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30))


ok = True
for x, y, what in (("A1", "B", "舊 vs 新（開關關）"), ("B", "C2", "新：關 vs 0.002"), ("B", "C5", "新：關 vs 0.005")):
    s = same_render(x, y)
    print(f"渲染＋radii {what}：{'✅ 逐位元相同' if s else '⛔ 不同'}")
    ok &= s
print(f"{'梯度':<12}{'噪音底 A1/A2':>14}{'舊 vs 新關':>12}{'判定':>6}{'0.002 相對差':>14}{'0.002 餘弦':>12}{'0.005 相對差':>14}{'0.005 餘弦':>12}")
for k in L["A1"]["grads"]:
    if float(L["A1"]["grads"][k].abs().max()) == 0.0:
        continue
    n, b = rel("A1", "A2", k), rel("A1", "B", k)
    pb = b <= 10 * n + 1e-6
    c2, c5 = cos("B", "C2", k), cos("B", "C5", k)
    pc = c2 > 0.95 and c5 > 0.95
    ok &= pb and pc
    print(f"{k:<12}{n:>14.2e}{b:>12.2e}{('✅' if pb and pc else '⛔'):>6}{rel('B', 'C2', k):>14.2e}{c2:>12.4f}{rel('B', 'C5', k):>14.2e}{c5:>12.4f}")
t = {k: L[k]["time"]["backward"] for k in ("A1", "B", "C2", "C5")}
print("backward 時間（ms，中位，單台相機）：" + "  ".join(f"{k} {v:.2f}" for k, v in t.items())
      + f"｜0.002 {100 * (t['C2'] / t['B'] - 1):+.1f}%、0.005 {100 * (t['C5'] / t['B'] - 1):+.1f}%（對新關）；新關對舊 {100 * (t['B'] / t['A1'] - 1):+.1f}%")
print("✅ 驗收通過" if ok else "⛔ 驗收沒過")
sys.exit(0 if ok else 1)
