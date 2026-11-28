"""★ 2026-11-29 資料準備去掉重複解碼（使用者「海面整條照你說的」）：
平面深度、海面物件 v2／v9、稠密起點三個工具都把 input/ 的 1920x1080 PNG 讀進來、用 cv2.INTER_AREA 縮成深度圖大小（960x540），
而且每張影像在每個它所屬的塊（約 5 塊）各讀一次 => 海面物件一塊的時間 40% 在解碼。
這裡：tools/make_rgb_cache.py 先把每張縮好存成 <dataset>/input_r960/<影像名>.npy（同一個 cv2.imread＋cv2.resize(INTER_AREA)，BGR uint8）；
工具讀 resized_bgr()：快取存在且大小相符就直接讀（逐位元相同），否則照舊解碼＋縮放。
SfM 影像檔改用 colmap_fast.read_images_binary_light（同一個 Image namedtuple，只是不讀這三個工具用不到的 xys／point3D_ids）。
"""
import os

import cv2
import numpy as np

CACHE_DIR = "input_r960"


def resized_bgr(D, nm, W, H):
    f = os.path.join(D, CACHE_DIR, nm + ".npy")
    if os.environ.get("PREP_NO_CACHE", "0") != "1" and os.path.exists(f):   # PREP_NO_CACHE=1＝照舊解碼（計時對照用）
        a = np.load(f)
        if a.shape == (H, W, 3):
            return a
    img = cv2.imread(os.path.join(D, "input", nm))
    if img is None:
        return None
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def read_images_fast(path):
    from internal.utils.colmap_fast import read_images_binary_light
    return read_images_binary_light(path)
