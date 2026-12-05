#!/usr/bin/env python
"""★ 12-05 自動選 SH 維數（使用者「現在加」）：讀全場景 SH 基底檔的 Mbar，DC 用 Schur 補扣掉後取 15 個特徵值，
選最小的 K 使累積能量 >= 門檻（預設 0.975），印出 shb 的編號 K+1（＝DC＋K 維）。
MatrixCity => 8（＝現行 shb8）；Mill-19 building／rubble => 10（`紀錄/現行方法.md` §3.1 的表）。
用法：python tools/sh_auto_k.py <基底檔 .npz> [門檻]"""
import sys
import numpy as np
M = np.load(sys.argv[1])["Mbar"]
eta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.975
e = np.clip(np.linalg.eigvalsh(M[1:, 1:] - np.outer(M[0, 1:], M[0, 1:]) / M[0, 0])[::-1], 0, None)
K = int(np.argmax(np.cumsum(e) / e.sum() >= eta)) + 1
print(K + 1)
