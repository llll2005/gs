#!/usr/bin/env python
"""★ 11-29 資料準備去掉重複解碼的驗證：新產出（tmpver_*）與現行檔案逐檔比對（npz 各陣列、png、npy、ply 位元組）。
用法：python tools/verify_prep_cache_1129.py <dataset> <現行子目錄> <新子目錄> [--glob 'block_*.npz'] [--names 清單檔（平面深度）]"""
import argparse, glob, hashlib, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dataset"); ap.add_argument("old"); ap.add_argument("new"); ap.add_argument("--glob", default="*")
a = ap.parse_args()
D = a.dataset
fs = sorted(glob.glob(os.path.join(D, a.new, "**", a.glob), recursive=True))
fs = [f for f in fs if os.path.isfile(f) and not f.endswith(".json")]
same = diff = miss = 0; bad = []
for f in fs:
    rel = os.path.relpath(f, os.path.join(D, a.new)); g = os.path.join(D, a.old, rel)
    if not os.path.exists(g):
        miss += 1; continue
    if f.endswith(".npz"):
        A, B = np.load(f, allow_pickle=True), np.load(g, allow_pickle=True)
        ok = set(A.files) == set(B.files) and all(np.array_equal(A[k], B[k]) for k in A.files)
    else:
        ok = hashlib.md5(open(f, "rb").read()).hexdigest() == hashlib.md5(open(g, "rb").read()).hexdigest()
    if ok:
        same += 1
    else:
        diff += 1; bad.append(rel)
print(f"[比對] {a.new} vs {a.old}（{a.glob}）：相同 {same}、不同 {diff}、現行沒有 {miss}" + (f"｜不同的例：{bad[:5]}" if bad else "") + ("  ✅" if diff == 0 and same > 0 else "  ⛔"), flush=True)
