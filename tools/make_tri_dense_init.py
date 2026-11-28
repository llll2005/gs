"""★ 2026-11-11 用 SfM 三角形校正深度做稠密初始化（每塊一個 xyz+rgb 的 PLY）。

做什麼：SfM＋補點（sfmfill_sweep44_crop/dup1，裁盒後的原始點，一顆不動）之外，把本塊訓練影像裡「可靠三角形內」的像素沿校正深度
        反投影成 3D 點，落進世界座標的體素；**至少 min_views 個不同視角都有點落在同一格**才算數（多視角一致，擋掉單張深度的離群值），
        每格取質心與平均顏色。已經有 SfM 點的格不再加點。體素邊長用二分法定，讓總顆數＝target_frac x 本塊 cap（cap＝平均 cap x SfM 點數分配權重）。
為什麼：現行初始化＝SfM 點複製 K 份（同一位置抖動），沒有新資訊；無紋理的地方（柏油路面、素色牆）沒有 SfM 點，要靠 MCMC 增生慢慢長過去，
        增生期因此不能短（11-10 3x3：增生期 40% 全面最差）；路面那一層沒蓋滿，是地下層的來源（紀錄/實驗分析/31）。
        校正深度在可靠三角形內誤差中位 0.05%（tools/probe/tri_depth_1111.py）=> 一開始就把看得到的表面鋪滿一層、顏色直接取影像。
        🟨 同類：EDGS（稠密對應點初始化、拿掉增生）、Mini-Splatting2（深度重新初始化）；我方的深度來源是 SfM 三角形校正單目。
沒有場景單位常數：體素邊長由目標顆數解出來；可靠度用三角形的無因次斜率與像素邊長。
輸出：<dataset>/<out>/dup1/block_<B>.ply（task_cmp.sh：CITYGS_CROP_INIT=<out> CITYGS_DUP44=1）
用法（lab，cwd＝repo 根目錄，CPU）：
  conda run -n gspl --no-capture-output python tools/make_tri_dense_init.py data/matrix_city/aerial/train/block_all --blocks 1 4 3
"""
import os, sys, json, time, argparse
import numpy as np
import cv2
sys.path.insert(0, ".")


def write_xyzrgb_ply(path, xyz, rgb):
    """與 tools/make_sfm_fill_init.py 同一個格式（只有 xyz＋rgb；尺度由 setup_from_pcd 從點雲算）。"""
    from plyfile import PlyData, PlyElement
    el = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    el["x"], el["y"], el["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    el["red"], el["green"], el["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def voxel_keys(xyz, origin, g):
    """世界座標 -> 體素整數鍵（int64；每軸 21 bit）。"""
    q = np.floor((xyz - origin) / g).astype(np.int64)
    if q.min() < 0 or q.max() >= (1 << 21):
        raise ValueError(f"體素索引超出 21 bit（g={g}，範圍 {q.min()}～{q.max()}）")
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def supported_voxels(xyz, rgb, view, origin, g, min_views, block_keys=None):
    """每個體素的質心／平均顏色，只留「不同視角數 >= min_views」而且不在 block_keys（已被 SfM 點佔用）裡的。回傳 (xyz [m,3], rgb [m,3])。"""
    k = voxel_keys(xyz, origin, g)
    uk, inv = np.unique(k, return_inverse=True)
    pair = np.unique(inv.astype(np.int64) * (int(view.max()) + 1) + view.astype(np.int64))
    nv = np.bincount(pair // (int(view.max()) + 1), minlength=len(uk))
    keep = nv >= min_views
    if block_keys is not None and len(block_keys):
        keep &= ~np.isin(uk, block_keys)
    cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    cen = np.stack([np.bincount(inv, weights=xyz[:, a], minlength=len(uk)) / cnt for a in range(3)], 1)
    col = np.stack([np.bincount(inv, weights=rgb[:, a].astype(np.float64), minlength=len(uk)) / cnt for a in range(3)], 1)
    return cen[keep], col[keep]


def count_supported(xyz, view, origin, g, min_views, block_xyz=None):
    k = voxel_keys(xyz, origin, g)
    uk, inv = np.unique(k, return_inverse=True)
    pair = np.unique(inv.astype(np.int64) * (int(view.max()) + 1) + view.astype(np.int64))
    nv = np.bincount(pair // (int(view.max()) + 1), minlength=len(uk))
    keep = nv >= min_views
    if block_xyz is not None and len(block_xyz):
        keep &= ~np.isin(uk, np.unique(voxel_keys(block_xyz, origin, g)))
    return int(keep.sum())


def solve_voxel(xyz, view, origin, n_want, min_views, block_xyz, g_hi, n_scan=40, iters=12):
    """找體素邊長 g，讓「有支撐、沒被 SfM 佔用」的格數 ≈ n_want。
    格數對 g 不單調：g 變小先變多（表面被切得更細），小到每格湊不滿 min_views 個視角後又變少。
    => 從大往小掃（每次 x 0.84），停在第一個格數 >= n_want 的 g（在「還有支撐」的那一支上），再和前一個 g 之間二分。
    掃完都不到 n_want（候選不夠密）=> 回傳格數最多的那個 g。回傳 (g, 格數)。"""
    g, prev, best = g_hi, None, (g_hi, -1)
    for _ in range(n_scan):
        n = count_supported(xyz, view, origin, g, min_views, block_xyz)
        if n > best[1]:
            best = (g, n)
        if n >= n_want:
            if prev is None:
                return g, n
            lo, hi = g, prev                      # count(lo) >= n_want > count(hi)
            for _ in range(iters):
                mid = np.sqrt(lo * hi)
                nm = count_supported(xyz, view, origin, mid, min_views, block_xyz)
                if nm >= n_want:
                    lo, n = mid, nm
                else:
                    hi = mid
            return lo, n
        if best[1] >= 0.2 * n_want and n < 0.5 * best[1]:   # 已經過了峰值、越切越少 => 不用再掃（格數還很少時不算，粗格多半被 SfM 佔滿）
            break
        prev, g = g, g * 0.84
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--blocks", type=int, nargs="+", required=True)
    ap.add_argument("--part", default="partition/partitions-dim_4_4_visibility_0.08")
    ap.add_argument("--depth", default="estimated_depths_tri")
    ap.add_argument("--base", default="sfmfill_sweep44_crop/dup1", help="SfM＋補點（裁盒後），一顆不動")
    ap.add_argument("--out", default="sfmfill_tri44_crop")
    ap.add_argument("--cap_avg", type=float, default=1e6); ap.add_argument("--alloc", default="configs/cap_alloc_sfm_g44.json")
    ap.add_argument("--target_frac", type=float, default=0.9, help="起始顆數＝此比例 x cap（init 跟 cap 走）")
    ap.add_argument("--m_c", type=float, default=0.15, help="裁盒外擴（x 內側塊尺寸；與 sfmfill_sweep44_crop 相同）")
    ap.add_argument("--view_step", type=int, default=2); ap.add_argument("--stride", type=int, default=3, help="深度圖像素的取樣步長")
    ap.add_argument("--slope_max", type=int, default=1); ap.add_argument("--size_max", type=int, default=2)
    ap.add_argument("--min_views", type=int, default=2)
    # ★ 2026-11-16 海面起點臂（Fable：海面沒有紋理，顆粒生在哪就留在哪；b1 海面上方 > 5 m 的起點 6,833 顆全是空中隨機補點）：
    ap.add_argument("--drop_fill", action="store_true",
                    help="拿掉 base 裡的空中隨機補點（make_sfm_fill_init 用 SfM 平均色填＝最常見的那個 RGB）；少掉的名額由下面的反投影點補滿（總顆數仍＝target_frac x cap）")
    ap.add_argument("--outside_hull", action="store_true",
                    help="斜率級 4（該影像 SfM 點的凸包外、外插的校正深度）的像素也反投影（只用在起點，不進任何 loss；凸包內照舊只收 slope_max／size_max）")
    # ★ 2026-11-17 平面物件（Fable 第三輪；使用者「作」）：tools/make_plane_depth.py 的平面外推逆深度（海面 kind 2、立面 kind 1）也反投影進起點；
    #   只在校正深度不可靠／沒有的像素（產生器本來就只放在那些像素）；一樣要多視角一致才算數。海面鋪滿到相機看得到的範圍，塔頂補在外推的牆面上。
    ap.add_argument("--plane_dir", default="", help="平面外推逆深度目錄（相對 dataset 或絕對路徑）；空＝不用")
    ap.add_argument("--plane_kinds", default="facade,sea")
    # ★ 11-17 v2（使用者「都做」後查到：v1 把平面候選和陸地候選一起解體素邊長 => 平面佔掉名額，陸地起點變稀（體素邊長 b1～b4 粗 3～41%），
    #   陸地面元變大、地下覆蓋 +0.2～0.5 層（tools/probe/ground_split_sea_1117.py：增加的全在陸地格）。
    #   v2＝陸地照原本稠密起點解（名額＝目標 − SfM 點 − 平面名額），平面點**另外**用自己的體素邊長解到平面名額；
    #   平面名額＝max(拿掉的空中補點數, plane_min_frac x 目標) => 陸地點數與原本稠密起點幾乎相同。
    ap.add_argument("--plane_sep", action="store_true", help="v2：平面點用自己的名額與體素邊長（不稀釋陸地起點）")
    ap.add_argument("--plane_min_frac", type=float, default=0.03)
    # ★ 11-17 使用者 viewer：平面 v1 在 b3 地底 2.5 km 出現兩塊上公里的大面元（＝海面霧）。來源是 base（SfM＋補點）裡的 SfM 離群點
    #   （b3 有 593 點在地下 1 km 以下，最深 −44.7 km；每一版起點都有）：海面上方的浮塊清掉後，它們從縫裡被看到、從底下替海面上色。
    #   => 拿掉高度低於「可靠 SfM（track>=3、誤差<1.5）高度 0.1 百分位 − 10% x (99.9 − 0.1 百分位)」的 base 點；候選點的下限也改用它
    #   （只砍下方：每一版起點都沒有高於 600 m 的點；上限若也用 99.9 百分位＋10% 只有 386 m，會砍掉 427 m 的塔尖）
    #   （原本用 base 的 min／max，被離群點撐大＝等於沒夾）。只用百分位與相對範圍，沒有場景單位。
    ap.add_argument("--drop_outliers", action="store_true")
    # ★ 11-17 規格 6 §3：海面改成 3D 海面物件的鋪磚（每個海面格的格心一顆，顏色＝贊成票影像的顏色中位），接在起點最後；
    #   平面點只留立面（海面的平面點不再反投影）；另存 block_<b>_sea.npy（哪幾列是海面層）。海面層有自己的名額，不佔 SfM 分配的 cap。
    ap.add_argument("--sea_object", default="", help="海面物件目錄（相對 dataset；tools/make_sea_object.py 的輸出）；空＝不用")
    # ★ 11-17 資料準備簡化（使用者「init 資料準備可以簡化／合併讓它更快？」「可以作」）：原本 rng 建在塊迴圈外、各塊輪流消耗 =>
    #   產出跟「同一個行程裡塊的順序」有關（11-10 的 b4 是在 [1, 4, 3] 的行程裡產生的，單獨重產就不同：37% 逐點相同、其餘差 2～5 mm）、
    #   而且不能逐塊平行。--seed_per_block＝每塊自己的種子 default_rng([0, 塊號]) => 與順序無關、可逐塊平行；預設關（舊產出照舊可重現）。
    ap.add_argument("--seed_per_block", action="store_true")
    a = ap.parse_args()
    PK = {"facade": 1, "sea": 2}
    pk_allow = [PK[k] for k in a.plane_kinds.split(",") if k in PK]
    if a.sea_object:
        pk_allow = [k for k in pk_allow if k != 2]           # 海面改由鋪磚負責
    pdir = os.path.join(a.dataset, a.plane_dir) if a.plane_dir else ""
    n_plane = {1: 0, 2: 0}
    import torch
    from plyfile import PlyData
    from internal.utils.colmap import read_cameras_binary, read_images_binary, qvec2rotmat
    D = a.dataset
    parts = torch.load(os.path.join(D, a.part, "partitions.pt"), map_location="cpu", weights_only=False)
    Rp = parts["extra_data"]["rotation_transform"][:3, :3].double().numpy()
    ids = parts["partition_coordinates"]["id"].numpy(); xys = parts["partition_coordinates"]["xy"].double().numpy()
    size = parts["scene_config"]["partition_size"].double().numpy()
    inner = np.median(np.minimum(size[:, 0], size[:, 1]))
    ref = np.median(size[(size[:, 0] < 10 * inner) & (size[:, 1] < 10 * inner)], axis=0)
    mc = a.m_c * ref.min()
    from prep_cache import read_images_fast
    cams = read_cameras_binary(os.path.join(D, "sparse/0/cameras.bin")); imgs = read_images_fast(os.path.join(D, "sparse/0/images.bin"))   # ★ 11-29 快速讀取（同欄位）
    by_name = {v.name: v for v in imgs.values()}
    W8 = json.load(open(a.alloc))["weights"]
    rng = np.random.default_rng(0)
    for b in a.blocks:
        t0 = time.time()
        if a.seed_per_block:
            rng = np.random.default_rng([0, int(b)])
        k = int(np.where((ids[:, 0] == b % 4) & (ids[:, 1] == b // 4))[0][0])
        lo, hi = xys[k] - mc, xys[k] + size[k] + mc
        cap = a.cap_avg * float(W8[str(b)]); target = int(a.target_frac * cap)
        v = PlyData.read(os.path.join(D, a.base, f"block_{b}.ply"))["vertex"].data
        bx = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64); bc = np.stack([v["red"], v["green"], v["blue"]], -1).astype(np.uint8)
        n_fill = 0; n_plane[1] = n_plane[2] = 0; n_out = 0
        if a.drop_fill:
            key = bc[:, 0].astype(np.int64) * 65536 + bc[:, 1].astype(np.int64) * 256 + bc[:, 2]
            uk, cnt = np.unique(key, return_counts=True)
            if cnt.max() >= max(1000, 0.002 * len(bx)):      # 補點全是同一個顏色；SfM 點不會有上千個完全同色
                fm = key == uk[cnt.argmax()]; n_fill = int(fm.sum()); bx, bc = bx[~fm], bc[~fm]
        if a.drop_outliers:
            if "zrel" not in locals():
                from internal.utils.colmap import read_points3D_binary
                _pts = read_points3D_binary(os.path.join(D, "sparse/0/points3D.bin"))
                _P = np.stack([q.xyz for q in _pts.values()]); _ok = np.array([(len(q.image_ids) >= 3) and (q.error < 1.5) for q in _pts.values()]); del _pts
                _z = (_P[_ok] @ Rp.T)[:, 2]; _lo, _hi = np.percentile(_z, [0.1, 99.9]); _mg = 0.1 * (_hi - _lo)
                zrel = (_lo - _mg, np.inf); del _P, _ok, _z      # 只砍下方：離群點都在地底；上方用原本的夾限（可靠 SfM 99.9 百分位＋10% 只有 386 m，會砍掉 427 m 塔尖）
            zbx = (bx @ Rp.T)[:, 2]; keep = (zbx >= zrel[0]) & (zbx <= zrel[1]); n_out = int((~keep).sum()); bx, bc = bx[keep], bc[keep]
        names = [l.strip() for l in open(os.path.join(D, a.part, "%03d_%03d.txt" % (b % 4, b // 4))) if l.strip()][:: a.view_step]
        XS, CS, VS, PS = [], [], [], []
        for vi, nm in enumerate(names):
            im = by_name.get(nm); f = os.path.join(D, a.depth, nm + ".npy")
            if im is None or not os.path.exists(f):
                continue
            inv = np.load(f); rel = np.load(os.path.join(D, a.depth + "_rel", nm + ".npy"))
            H, W = inv.shape
            cam = cams[im.camera_id]; fx, fy, cx, cy = cam.params[:4]
            sx, sy = W / cam.width, H / cam.height
            oy, ox = rng.integers(0, a.stride, 2)
            vv, uu = np.meshgrid(np.arange(oy, H, a.stride), np.arange(ox, W, a.stride), indexing="ij")
            i_ = inv[vv, uu]; r_ = rel[vv, uu]
            ok = (i_ > 1e-6) & ((((r_ & 7) <= a.slope_max) & ((r_ >> 3) <= a.size_max)) | (a.outside_hull & ((r_ & 7) == 4)))
            okp = np.zeros_like(ok)
            if pdir and os.path.exists(os.path.join(pdir, nm + ".npy")):
                pinv = np.load(os.path.join(pdir, nm + ".npy")).astype(np.float32); pkd = cv2.imread(os.path.join(pdir, nm + "_k.png"), cv2.IMREAD_UNCHANGED)
                if pinv.shape == inv.shape and pkd is not None:
                    p_ = pinv[vv, uu]; k_ = pkd[vv, uu]
                    okp = (p_ > 1e-6) & np.isin(k_, pk_allow) & ~ok
                    for kk in (1, 2):
                        n_plane[kk] += int((okp & (k_ == kk)).sum())
                    i_ = np.where(okp, p_, i_); ok = ok | okp
            if not ok.any():
                continue
            z = 1.0 / i_[ok].astype(np.float64)
            u = (uu[ok] + 0.5) / sx; w_ = (vv[ok] + 0.5) / sy
            Xc = np.stack([(u - cx) / fx * z, (w_ - cy) / fy * z, z], 1)
            R = qvec2rotmat(im.qvec); t = np.asarray(im.tvec, dtype=np.float64)
            Xw = (Xc - t) @ R
            xy = (Xw @ Rp.T)[:, :2]
            inb = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
            if not inb.any():
                continue
            from prep_cache import resized_bgr               # ★ 11-29 縮好的快取（逐位元相同）
            img = resized_bgr(D, nm, W, H)[..., ::-1]
            XS.append(Xw[inb].astype(np.float32)); CS.append(img[vv[ok][inb], uu[ok][inb]]); VS.append(np.full(int(inb.sum()), vi, np.int32))
            PS.append(okp[ok][inb])
        X = np.concatenate(XS).astype(np.float64); C = np.concatenate(CS); V = np.concatenate(VS); PF = np.concatenate(PS)
        # 高度範圍夾在 SfM＋補點的範圍內（外擴 10%）：少數離群的深度會把點丟到很遠，撐大體素索引的範圍
        zr = (X @ Rp.T)[:, 2]; zb = (bx @ Rp.T)[:, 2]; zm = 0.1 * float(zb.max() - zb.min())
        inz = (zr >= zb.min() - zm) & (zr <= zb.max() + zm)
        if a.drop_outliers:
            inz &= (zr >= zrel[0]) & (zr <= zrel[1])
        n_cand0 = len(X); X, C, V, PF = X[inz], C[inz], V[inz], PF[inz]
        from scipy.spatial import cKDTree
        sub = bx[rng.choice(len(bx), min(len(bx), 50000), replace=False)]
        nn = float(np.median(cKDTree(bx).query(sub, k=2)[0][:, 1]))          # SfM＋補點的近鄰間距中位（只當掃描起點的尺度與報告用）
        origin = np.minimum(X.min(0), bx.min(0)) - 1e-3
        g_p, n_p = None, 0
        if a.plane_sep and pdir and PF.any():
            b_plane = max(n_fill, int(a.plane_min_frac * target))
            n_want = max(target - len(bx) - b_plane, 0)
            XL, CL, VL = X[~PF], C[~PF], V[~PF]
            g, n_got = solve_voxel(XL, VL, origin, n_want, a.min_views, bx, 64.0 * nn)
            dxl, dcl = supported_voxels(XL, CL, VL, origin, g, a.min_views, np.unique(voxel_keys(bx, origin, g)))
            occ = np.concatenate([bx, dxl])
            g_p, n_got_p = solve_voxel(X[PF], V[PF], origin, b_plane, a.min_views, occ, 64.0 * nn)
            dxp, dcp = supported_voxels(X[PF], C[PF], V[PF], origin, g_p, a.min_views, np.unique(voxel_keys(occ, origin, g_p)))
            n_p = len(dxp)
            dx, dc = np.concatenate([dxl, dxp]), np.concatenate([dcl, dcp])
            n_want = n_want + b_plane
        else:
            n_want = max(target - len(bx), 0)
            g, n_got = solve_voxel(X, V, origin, n_want, a.min_views, bx, 64.0 * nn)
            dx, dc = supported_voxels(X, C, V, origin, g, a.min_views, np.unique(voxel_keys(bx, origin, g)))
        out = os.path.join(D, a.out, "dup1", f"block_{b}.ply")
        XO = np.concatenate([bx, dx]); CO = np.concatenate([bc, np.clip(np.round(dc), 0, 255).astype(np.uint8)]); n_sea = 0
        if a.sea_object:
            sof = os.path.join(D, a.sea_object, f"block_{b}.npz")
            if os.path.exists(sof):            # ★ 11-17 全場景：沒有海的塊 make_sea_object 會跳過、不寫 npz => 不加鋪磚，標記全 False
                so = np.load(sof)
                XO = np.concatenate([XO, so["tiles"]]); CO = np.concatenate([CO, so["colors"].astype(np.uint8)]); n_sea = len(so["tiles"])
            else:
                print(f"b{b}：沒有海面物件（{sof}）=> 不加鋪磚（海面層 0 顆）", flush=True)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.save(os.path.join(D, a.out, "dup1", f"block_{b}_sea.npy"), np.concatenate([np.zeros(len(XO) - n_sea, bool), np.ones(n_sea, bool)]))
        write_xyzrgb_ply(out, XO.astype(np.float32), CO)
        # 報告：體素邊長對 SfM 近鄰間距、對像素足跡的倍數（都只是描述，不是門檻）
        print(f"b{b}：cap {cap:,.0f} => 目標 {target:,}｜SfM＋補點 {len(bx):,}{f'（拿掉空中補點 {n_fill:,}）' if a.drop_fill else ''}{f'（拿掉高度離群 {n_out:,}；可靠 SfM 高度範圍 {zrel[0]:.3f}～{zrel[1]:.3f}）' if a.drop_outliers else ''}{'｜凸包外也反投影' if a.outside_hull else ''}{f'｜平面像素 立面 {n_plane[1]:,}、海面 {n_plane[2]:,}' if pdir else ''}｜視角 {len(names)}、候選 {len(X):,}（高度範圍外丟掉 {n_cand0 - len(X):,}）｜體素邊長 {g:.5f}（SfM 近鄰間距中位 {nn:.5f} 的 {g / nn:.2f} 倍）｜"
              f"{f'海面鋪磚 {n_sea:,}（另外的名額）｜' if a.sea_object else ''}稠密點 {len(dx):,}（要 {n_want:,}）{f'＝陸地 {len(dx) - n_p:,}＋平面 {n_p:,}（平面體素邊長 {g_p:.5f}）' if g_p is not None else ''} => 共 {len(bx) + len(dx):,}（{(len(bx) + len(dx)) / cap:.2f} cap）｜{time.time() - t0:.0f} s => {out}", flush=True)
    print("DONE make_tri_dense_init", flush=True)


if __name__ == "__main__":
    main()
