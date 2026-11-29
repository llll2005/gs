"""11-29 使用者「SH 白色是不是沿用 LowRankSH」：對最終版每顆 21 個 SH 係數（7 方向 x 3 色版）做全域 PCA（SHAC-PCA 做法），看前 7 個主成分是不是白色。lab：PYTHONPATH=. python tools/probe/pca21_1129.py"""
import torch
ck = torch.load("outputs/lab/fs1122_base10_f32/checkpoints/merged.ckpt", map_location="cpu", weights_only=False)
M = ck["state_dict"]["gaussian_model.gaussians.shs_rest"].float()      # [N,7,3]（全域基底係數；U 正交 => 係數能量＝函數能量）
op = torch.sigmoid(ck["state_dict"]["gaussian_model.gaussians.opacities"].float().view(-1)); del ck
X = M[op > 0.5].reshape(-1, 21).double()                                # 每顆一列：7 個方向 x 3 色版（LowRankSH SHAC-PCA 的 45 維換成我們的 21 維）
G = X.T @ X; tot = float(torch.trace(G))
ev, V = torch.linalg.eigh(G); ev, V = ev.flip(0), V.flip(1)
cum = torch.cumsum(ev, 0) / tot
print("N", X.shape[0], "PCA 累積能量 k=1..21:", " ".join(f"{100*float(c):.1f}" for c in cum))
w = torch.ones(3, dtype=torch.float64) / 3 ** 0.5
Pw = torch.kron(torch.eye(7, dtype=torch.float64), w[None, :])          # [7,21]：白色 x 每個方向（我們的 shw8）
print("白色秩 1（固定 7 維，不看資料）能量:", f"{100*float(torch.trace(Pw @ G @ Pw.T))/tot:.2f}%", "｜PCA 前 7 維:", f"{100*float(cum[6]):.2f}%")
Vk = V[:, :7]
print("PCA 前 7 維與白色子空間重疊（主角 cos² 平均）:", f"{float((Vk.T @ Pw.T).pow(2).sum())/7:.3f}")
for j in range(7):
    v = V[:, j].reshape(7, 3); c = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    wt = v.norm(dim=1) ** 2
    print(f"  PC{j+1} 能量 {100*float(ev[j])/tot:.1f}%｜色版方向與白色 |cos|（依方向加權）{float((c @ w).abs().mul(wt).sum()/wt.sum()):.3f}｜主要落在方向 #{int(wt.argmax())+1}")
print("DONEPCA21")
