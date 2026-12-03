"""12-04 消融「拿掉校正深度稠密起點」的起點：SfM（＋補點）起點 ＋ 原本的海面鋪磚（海面機制照開，只換陸地起點）。
底＝sfmfill_sweep44_crop/dup2（11-15 採用稠密起點之前的起點，每點複製 2 份）；海面鋪磚取自 sfmfill_tri44sea9nd_crop/dup1 標記為海面的那幾列。
輸出 <dataset>/<out>/dup1/block_<B>.ply 與 block_<B>_sea.npy（哪幾列是海面層），格式同 make_tri_dense_init。純 CPU，不動現有檔案。
用法：python tools/make_nodense_init.py <dataset> --blocks 1 2 4
"""
import argparse, os
import numpy as np
from plyfile import PlyData
from make_tri_dense_init import write_xyzrgb_ply

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--blocks", type=int, nargs="+", required=True)
ap.add_argument("--base", default="sfmfill_sweep44_crop/dup2")
ap.add_argument("--sea_src", default="sfmfill_tri44sea9nd_crop/dup1")
ap.add_argument("--out", default="sfmfill_nodense9nd_crop")
a = ap.parse_args()


def load(p):
    v = PlyData.read(p)["vertex"].data
    return np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64), np.stack([v["red"], v["green"], v["blue"]], -1).astype(np.uint8)


for b in a.blocks:
    X, C = load(os.path.join(a.dataset, a.base, f"block_{b}.ply"))
    Xs, Cs = load(os.path.join(a.dataset, a.sea_src, f"block_{b}.ply"))
    m = np.load(os.path.join(a.dataset, a.sea_src, f"block_{b}_sea.npy"))
    assert len(m) == len(Xs), (len(m), len(Xs))
    assert not m.any() or m[len(m) - int(m.sum()):].all(), "海面鋪磚應該接在最後"
    XO, CO = np.concatenate([X, Xs[m]]), np.concatenate([C, Cs[m]])
    mask = np.concatenate([np.zeros(len(X), bool), np.ones(int(m.sum()), bool)])
    d = os.path.join(a.dataset, a.out, "dup1"); os.makedirs(d, exist_ok=True)
    write_xyzrgb_ply(os.path.join(d, f"block_{b}.ply"), XO.astype(np.float32), CO)
    np.save(os.path.join(d, f"block_{b}_sea.npy"), mask)
    print(f"b{b}：SfM 起點 {len(X):,}（原本稠密起點不含海面 {len(Xs) - int(m.sum()):,}）＋海面鋪磚 {int(m.sum()):,} => {len(XO):,}", flush=True)
print("DONE make_nodense_init")
