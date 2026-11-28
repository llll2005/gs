#!/usr/bin/env python
"""★ 2026-11-29 見 tools/prep_cache.py：每張訓練影像解碼一次、縮成 --size（預設 960x540，同深度圖）存 <dataset>/input_r960/<影像名>.npy。
用法（CPU）：python tools/make_rgb_cache.py <dataset> [--nproc 12] [--names <清單檔>]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = None


def _one(nm):
    out = os.path.join(A.dataset, "input_r960", nm + ".npy")
    if os.path.exists(out):
        return 0
    img = cv2.imread(os.path.join(A.dataset, "input", nm))
    if img is None:
        return 1
    r = cv2.resize(img, (A.size[0], A.size[1]), interpolation=cv2.INTER_AREA)
    tmp = out + ".tmp.npy"
    np.save(tmp, r)
    os.replace(tmp, out)
    return 0


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--nproc", type=int, default=12); ap.add_argument("--size", type=int, nargs=2, default=[960, 540])
    ap.add_argument("--names", default="")
    A = ap.parse_args()
    os.makedirs(os.path.join(A.dataset, "input_r960"), exist_ok=True)
    if A.names:
        names = [l.strip() for l in open(A.names) if l.strip()]
    else:
        from internal.utils.colmap_fast import read_images_binary_light
        names = sorted(v.name for v in read_images_binary_light(os.path.join(A.dataset, "sparse/0/images.bin")).values())
    t0 = time.time()
    with Pool(A.nproc) as p:
        bad = sum(p.map(_one, names, chunksize=16))
    print(f"[rgb-cache] {len(names)} 張 => {A.dataset}/input_r960（{A.size[0]}x{A.size[1]}）｜讀不到 {bad}｜{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
