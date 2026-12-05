"""換塊評測：合併模型只換掉一塊，量「這一塊換配方」在合併後的真實影響（2026-10-10）。

背景：單塊 held-out 的畫面只有 11~15% 是塊內內容（mergeview），val⊂train 也是整張畫面 => 兩把尺都混了
「單塊模型帶了多少塊外內容」，而合併（utils/merge_citygs_ckpts.py）會把塊外顆粒全部丟掉。
b12 實例：我方單塊 −3.84 dB vs 官方，合併後 +0.73（紀錄/實驗分析/09 §0.2b）。

做法（只渲染）：
  基準   = 現成的 4x4 合併模型（預設 full44_best）原樣
  換塊後 = 基準去掉「落在第 B 塊分區盒內」的顆粒（就是當初由第 B 塊貢獻的那批），
           換成候選 ckpt 中落在同一個盒內的顆粒 —— 與 merge 完全相同的歸屬規則（rotation_transform → contract → is_in_bounding_boxes）
  => 換塊後的模型就是「其他 15 塊不變、只有第 B 塊換配方」的真實合併模型；鄰塊遮擋、塊外內容被丟掉，都和真正合併一樣。
評分：官方 741 幀 test，報「第 B 塊視角」（相機落在該塊訓練相機 AABB 內）與「全部 741 幀」的 PSNR／SSIM／LPIPS＋失敗 tile。
⚠ 候選必須是 4x4 格子（block_dim [4,4]）訓練的；5x5 的跑次沒有可換進去的合併模型。
⚠ 自我檢查：把基準自己的第 B 塊 ckpt 換回去（--sanity）應該與基準幾乎相同（只差盒邊界上的並列顆粒）。

用法：python tools/swap_block_eval.py --block 6 --cand <候選.ckpt> [<候選2.ckpt> ...] [--names a b] [--sanity] [--all]
"""
import argparse
import time
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


def block_mask(xyz, parser_cfg):
    from internal.utils.citygs_partitioning_utils import CityGSPartitioning, PartitionCoordinates
    parts = torch.load(os.path.join(os.path.dirname(parser_cfg.image_list), "partitions.pt"))
    coords = PartitionCoordinates(id=parts["partition_coordinates"]["id"], xy=parts["partition_coordinates"]["xy"])
    boxes = coords.get_bounding_boxes(parts["scene_config"]["partition_size"], enlarge=0.)
    x = xyz.detach().cpu() @ parts["extra_data"]["rotation_transform"][:3, :3].T
    if parts["scene_config"]["contract"]:
        x = CityGSPartitioning.contract_to_unisphere(x[:, :2], parts["scene_config"]["aabb"], ord=torch.inf)
    return CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=boxes, coordinates=x[:, :2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--cand", nargs="*", default=[])
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--merged_run", default="outputs/lab/full44_best")
    ap.add_argument("--sanity", action="store_true", help="另外把基準自己的第 B 塊 ckpt 換回去，應與基準幾乎相同")
    ap.add_argument("--all", action="store_true", help="另外評全部 741 幀（較慢）")
    ap.add_argument("--train_dir", default="data/matrix_city/aerial/train/block_all")
    ap.add_argument("--test_dir", default="data/matrix_city/aerial/test/block_all_test_official2")
    ap.add_argument("--grid", type=int, nargs=2, default=[4, 4], help="候選的分區格子（本機測試可用 5 5）")
    ap.add_argument("--views", choices=["heldout", "train"], default="heldout", help="train＝第一個候選自己的訓練相機（本機功能測試用）")
    ap.add_argument("--max_views", type=int, default=100000)
    ap.add_argument("--save_frames", nargs="*", default=[], help="★ 11-18 存這幾幀（test 影像名去副檔名，例 0226 0269）的「GT｜各變體」橫排 PNG 到 --save_dir（看圖確認用）")
    ap.add_argument("--save_dir", default="logs/swap_frames")
    ap.add_argument("--cat", action="store_true", help="★ 11-28 幾何區域再依物件類別（地面／海面／屋頂／立面／其他，用基準合併模型的渲染法線＋世界高度分）與高度帶分開算 PSNR")
    ap.add_argument("--delta_ref", default=None, help="★ 11-28 類別表的 Δ 對哪個變體（名稱；預設＝基準原樣）")
    ap.add_argument("--perframe_json", default="", help="★ 11-28 存逐幀（整張 PSNR、幾何區域 PSNR、各類別 se/像素數）到這個 JSON")
    ap.add_argument("--resid_q", action="store_true", help="★ 12-05 晚（需要 --cat）：各類別每個顏色通道的誤差 |渲染 − GT| 分位數（50/80/90/95/99%）、落在 δ 候選以下的比例、|e|>0.2 佔 Σe² 的比例（Huber 的 δ 要設多小）")
    ap.add_argument("--load_cpu", action="store_true", help="★ 11-15 合併模型與候選先在 CPU 載入（本機 6 GB 卡＋viewer：整個合併模型一次搬上 GPU 會 OOM）；每個變體組好才上 GPU，結果相同")
    a = ap.parse_args()
    from internal.utils.gaussian_model_loader import GaussianModelLoader
    from internal.utils.ssim import ssim as ssim_fn
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    import eval_official_test as eot
    dev = torch.device("cuda")
    B = a.block

    mck = sorted(glob.glob(os.path.join(a.merged_run, "checkpoints", "*.ckpt")))
    mck = [c for c in mck if os.path.basename(c) == "merged.ckpt"] or mck
    ldev = torch.device("cpu") if a.load_cpu else dev
    model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(mck[-1], device=ldev, eval_mode=True)
    if a.load_cpu and hasattr(renderer, "to"):
        renderer = renderer.to(dev)
    for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train"):
        setattr(renderer, f, False)      # 訓練期加速旗標（渲染逐位元相同）；本機光柵器可能沒重編這些欄位（同 tower_probe／discriminant_race）
    base = {k: v.detach().cpu() for k, v in model.properties.items()}   # 17.6M 顆約 4 GB：放 CPU，每個變體組好才搬上 GPU（10-10 三個任務同卡時 OOM）
    model.properties = {k: v[:1].to(dev) for k, v in base.items()}
    if a.load_cpu and hasattr(model, "to"):
        model.to(dev)
    torch.cuda.empty_cache()
    print(f"[基準] {mck[-1]}  N={base['means'].shape[0]:,}")

    cands = list(a.cand)
    names = list(a.names or [os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(c)))) for c in cands])
    assert a.cand or a.sanity, "至少給一個 --cand 或 --sanity"
    if a.sanity:
        sc = sorted(glob.glob(os.path.join(a.merged_run, "blocks", f"block_{B}", "checkpoints", "*step=60000.ckpt")))
        assert sc, f"找不到基準的 block {B} ckpt"
        cands.insert(0, sc[0]); names.insert(0, "自我檢查（基準自己的塊）")

    variants = [("基準（原樣）", None)]   # 換塊後的屬性在渲染時才組（每個 17M+ 顆約 4 GB，不同時常駐）
    mmask = None
    valpha = {}
    for c, nm in zip(cands, names):
        ck = torch.load(c, map_location="cpu"); pc = ck["datamodule_hyper_parameters"]["parser"]; del ck
        bd = list(pc.block_dim or [])
        assert bd == list(a.grid) and pc.block_id == B, f"{c}：block_dim {bd}／block_id {pc.block_id}，要 {list(a.grid)}／{B}"
        pc0 = pc
        if mmask is None:
            mmask = block_mask(base["means"], pc)[B]
            print(f"[基準] 第 {B} 塊盒內 {int(mmask.sum()):,} 顆（換掉這批）")
        cm, crend, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(c, device=ldev, eval_mode=True)
        # ★ 11-29 alpha 上限是候選訓練時的 renderer 設定（a999／a1）：渲染這個變體時用它自己的上限（原本一律用合併模型的 0.99 => 訓練／評測不一致）
        valpha[nm] = (bool(getattr(crend, "alpha_max_999", False)), bool(getattr(crend, "alpha_max_one", False)), float(getattr(crend, "opacity_gain", 1.0)))
        if valpha[nm][0] or valpha[nm][1] or valpha[nm][2] != 1.0:
            print(f"[{nm}] alpha 上限：{'1' if valpha[nm][1] else ('0.999' if valpha[nm][0] else '0.99')}、不透明度倍數 {valpha[nm][2]:g}（渲染這個變體時照它訓練的設定）", flush=True)
        cp = {k: v for k, v in cm.properties.items()}
        # SH 階數較低的候選（best0sh2／1／0）：shs_rest 補 0 到基準的長度 —— 高階係數為 0 與低階渲染完全等價（10-11）
        # ⚠ 2026-10-17：eval_mode=True 載入時 SH 合併成單一 `shs`（DC 在第 0 個）=> 原本只看 `shs_rest` 的補 0 從沒生效、SH 換塊三次失敗
        for _k in ("shs_rest", "shs"):
            if _k in cp and _k in base and cp[_k].shape[1] < base[_k].shape[1]:
                r = cp[_k]
                cp[_k] = torch.cat([r, torch.zeros((r.shape[0], base[_k].shape[1] - r.shape[1], r.shape[2]), dtype=r.dtype, device=r.device)], 1)
                print(f"[{nm}] SH 較低：{_k} {r.shape[1]} -> {cp[_k].shape[1]} 補 0")
        if "tex" in cp and "tex" not in base:            # ★ 11-28 面內亮度漸變：基準沒有 => 補 0（渲染與沒有 tex 逐位元相同），renderer 才會交給光柵器
            base["tex"] = torch.zeros((base["means"].shape[0], 2), dtype=base["means"].dtype)
            model._names = tuple(model._names) + ("tex",)
            for _vn, _vc in variants:
                if _vc is not None and "tex" not in _vc:
                    _vc["tex"] = torch.zeros((_vc["means"].shape[0], 2), dtype=_vc["means"].dtype)
            print(f"[{nm}] 有面內亮度漸變（tex）：基準與其他變體補 0", flush=True)
        if "tex" in base and "tex" not in cp:
            cp["tex"] = torch.zeros((cp["means"].shape[0], 2), dtype=cp["means"].dtype, device=cp["means"].device)
        # ★ 11-29 固定厚度：厚度是候選的 renderer 設定（surf_thick_ratio）=> 換成逐顆 property `thick`（候選塊＝比例、基準與其他變體＝0，
        #   renderer 讀到 property 就逐顆用；0＝沒有厚度、逐位元同原寫法）
        _thr = float(getattr(crend, "surf_thick_ratio", 0.0) or 0.0)
        if _thr > 0 and "thick" not in base:
            base["thick"] = torch.zeros((base["means"].shape[0], 1), dtype=base["means"].dtype)
            model._names = tuple(model._names) + ("thick",)
            for _vn, _vc in variants:
                if _vc is not None and "thick" not in _vc:
                    _vc["thick"] = torch.zeros((_vc["means"].shape[0], 1), dtype=_vc["means"].dtype)
            print(f"[{nm}] 有固定厚度（比例 {_thr:g}）：基準與其他變體的顆粒厚度 0", flush=True)
        if "thick" in base:
            cp["thick"] = torch.full((cp["means"].shape[0], 1), _thr, dtype=cp["means"].dtype, device=cp["means"].device)
        assert set(cp) == set(base) and all(cp[k].shape[1:] == base[k].shape[1:] for k in base), f"{nm}：屬性與基準不同（SH 階數？）"
        cmask = block_mask(cp["means"], pc)[B].to(cp["means"].device)
        variants.append((nm, {k: cp[k][cmask].detach().cpu().clone() for k in base}))
        print(f"[{nm}] 塊內 {int(cmask.sum()):,}／{cm.n_gaussians:,} 顆 => 換塊後 N={int((~mmask).sum()) + int(cmask.sum()):,}")
        del cm, cp

    if a.views == "heldout":
        names_t, cams = eot.load_test_cameras(a.test_dir, 1.2)
        gt_path = lambda i: os.path.join(a.test_dir, "images_1.2", names_t[i])
        centres = np.array([(-cams.R[i].numpy().T @ cams.T[i].numpy()) for i in range(len(names_t))])
        lo, hi, _ = eot.block_bounds(a.train_dir, B, list(a.grid))
        selB = [i for i in range(len(names_t)) if np.all(centres[i] >= lo) and np.all(centres[i] <= hi)][:a.max_views]
    else:
        ck = torch.load(cands[0], map_location="cpu"); dmh = ck["datamodule_hyper_parameters"]; del ck
        if getattr(dmh["parser"], "points_from", None) == "ply":
            dmh["parser"].points_from = "random"
        ts = dmh["parser"].instantiate(path=dmh["path"], output_path="/tmp", global_rank=0).get_outputs().train_set
        names_t, cams = list(ts.image_names), ts.cameras
        gt_path = lambda i: ts.image_paths[i]
        selB = np.linspace(0, len(names_t) - 1, min(a.max_views, len(names_t))).round().astype(int).tolist()
    sets = [(f"第 {B} 塊視角（{len(selB)} 幀）", selB)]
    if a.all:
        sets.append((f"全部 {len(names_t)} 幀", list(range(len(names_t)))))
    lp = LearnedPerceptualImagePatchSimilarity(normalize=True, net_type="alex").to(dev)
    bg = torch.zeros(3, device=dev)
    res = {}
    # 10-11 使用者：本塊區域再依「離分區接縫的距離」分組（tile 中心用基準合併模型的深度反推世界座標；函式沿用 tools/seam_failure.py，已自檢 z 深度）
    #   => 換配方（例如塊外池去重）若只在接縫附近傷害、離接縫遠的地方不變，可以直接看出來
    import seam_failure as sf
    _parts = torch.load(os.path.join(os.path.dirname(pc0.image_list), "partitions.pt"))
    _Rp = _parts["extra_data"]["rotation_transform"][:3, :3].float().to(dev)
    _mn, _mx, _int, _unit = (x.to(dev) for x in sf.seam_frame(_parts))
    SB = [0.0, 0.05, 0.1, 0.2, 0.3, 10.0]
    T = 48
    tdist = {}
    regeo = {}
    rbin = {}
    rq, rq2 = {}, {}   # ★ 12-05 晚 --resid_q：變體 -> [類別 5＋整個幾何區域, 2000 格] 的元素數／Σe²
    rcat = {}    # ★ 11-28 --cat：每幀每像素的類別與高度帶（基準合併模型決定，各變體共用）
    racc = {}    # 變體 -> (類別 5＋高度帶 5, [se 總和, 像素數])
    rfr = {}     # 變體 -> {幀名: {...}}（--perframe_json）
    CATS = ["海面", "地面", "屋頂", "立面", "其他"]
    HB = ["<3m", "3~50m", "50~150m", "150~250m", ">250m"]
    rms = {}     # ★ 2026-10-23 使用者（「維持高速的情況下維持分數」）：換塊後合併模型在第 B 塊視角的渲染時間，與品質同表 => 修法要同時看兩欄
    need = sorted(set(i for _, s in sets for i in s))
    # 「本塊負責區域」：基準第 B 塊的顆粒單獨渲染時 alpha > 0.5 的像素（合併後這些像素主要由第 B 塊決定）；
    #   整張畫面的 PSNR 會被其他 15 塊稀釋（塊視角上第 B 塊只佔畫面一部分），這個區域的 PSNR 才是第 B 塊換配方的直接效果。
    region = {}
    with torch.no_grad():
        model.properties = {k: v[mmask].to(dev) for k, v in base.items()}
        for i in need:
            o = renderer(cams[i].to_device(dev), model, bg_color=bg)
            region[i] = (o["rend_alpha"].reshape(o["render"].shape[1:]) > 0.5).cpu()
        frac = np.mean([float(region[i].float().mean()) for i in need])
        print(f"[區域] 第 {B} 塊負責的像素佔畫面平均 {100 * frac:.1f}%", flush=True)
        _a0 = (bool(getattr(renderer, "alpha_max_999", False)), bool(getattr(renderer, "alpha_max_one", False)), float(getattr(renderer, "opacity_gain", 1.0)))
        for vn, cin in variants:
            _va = valpha.get(vn, _a0)
            renderer.alpha_max_999, renderer.alpha_max_one = _va[0], _va[1]   # ★ 11-29 每個變體用自己訓練時的 alpha 上限（整張畫面；0.99 -> 1 對其他塊影響 < 0.2% 像素）
            renderer.opacity_gain = 1.0   # ★ 11-29 不透明度倍數只乘在換進來的那一塊（第一版乘在整個場景 => 其他 15 塊被改壞、整張 −1.4 dB）
            _g = float(_va[2]) if len(_va) > 2 else 1.0
            props = {k: (base[k] if cin is None else torch.cat([base[k][~mmask], (cin[k] * _g if (k == "opacities" and _g != 1.0) else cin[k])], 0)).to(dev) for k in base}
            model.properties = props
            per = {}
            ms = []
            # 計時另跑一輪（只渲染、不算指標）：10-23 第一版混在指標迴圈裡，同一個模型「基準」與「自我檢查」差 8%（暖機）
            for _ in range(5):
                renderer(cams[selB[0]].to_device(dev), model, bg_color=bg)
            for i in selB:
                cam = cams[i].to_device(dev)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                renderer(cam, model, bg_color=bg)
                torch.cuda.synchronize(); ms.append((time.perf_counter() - t0) * 1e3)
            for i in need:
                cam = cams[i].to_device(dev)
                oo = renderer(cam, model, bg_color=bg)
                out = oo["render"].clamp(0, 1)
                ny, nx = out.shape[1] // T, out.shape[2] // T
                if cin is None:          # 基準：算每個 tile 離接縫的距離（之後各變體共用）
                    z = oo["surf_depth"][0][:ny * T, :nx * T].reshape(ny, T, nx, T).permute(0, 2, 1, 3).reshape(ny, nx, -1).median(-1).values
                    vv, uu = torch.meshgrid(torch.arange(ny, device=dev), torch.arange(nx, device=dev), indexing="ij")
                    u = (uu.float() + 0.5) * T; v = (vv.float() + 0.5) * T
                    pcm = torch.stack([(u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z], -1).reshape(-1, 3)
                    xw = (pcm - cams.T[i].to(dev).float()) @ cams.R[i].to(dev).float()
                    dd = sf.seam_distance((xw @ _Rp.T)[:, :2], _mn, _mx, _int, _unit)
                    dd[z.reshape(-1) <= 0] = float("nan")
                    tdist[i] = torch.bucketize(torch.nan_to_num(dd, nan=-1.0), torch.tensor(SB[1:-1], device=dev)).masked_fill(torch.isnan(dd), -1).cpu()
                    # ★ 2026-10-12 幾何區域：基準合併模型的表面深度把**每個像素**反推回世界座標，落在第 B 塊分區盒內且 alpha>0.5。
                    #   上面的 alpha 區域（第 B 塊顆粒單獨渲染 alpha>0.5）會被靠近相機的大顆粒撐出假區域
                    #   （tools/discriminant_race.py 實測：單塊模型上隨機剪 30% 分數一位不差）=> 兩者並列，定案以幾何區域為準。
                    H_, W_ = out.shape[1:]
                    zz = oo["surf_depth"][0].reshape(H_, W_)
                    v2, u2 = torch.meshgrid(torch.arange(H_, device=dev), torch.arange(W_, device=dev), indexing="ij")
                    pc2 = torch.stack([(u2 + 0.5 - cam.cx) / cam.fx * zz, (v2 + 0.5 - cam.cy) / cam.fy * zz, zz], -1).reshape(-1, 3)
                    xw2 = (pc2 - cams.T[i].to(dev).float()) @ cams.R[i].to(dev).float()
                    regeo[i] = (block_mask(xw2, pc0)[B].reshape(H_, W_).to(dev) & (zz > 0)
                                & (oo["rend_alpha"].reshape(H_, W_) > 0.5)).cpu()
                    if a.cat:
                        # 世界 +z 朝上（單位＝100 m）；海平面約 z −0.034、地面約 0（tools/probe/monodepth_sea_1102.py）
                        #   水平（|n_z|>0.8）：z<=−0.02 海面、−0.02~0.03 地面、>=0.03 屋頂；|n_z|<0.3 立面；其餘＝其他（斜面、樹、車…）
                        nr = oo["rend_normal"].reshape(3, H_, W_)
                        nz = (nr[2] / nr.norm(dim=0).clamp_min(1e-6)).abs()
                        zw = xw2[:, 2].reshape(H_, W_)
                        hor = nz > 0.8
                        cc = torch.full((H_, W_), 4, dtype=torch.uint8, device=dev)
                        cc[nz < 0.3] = 3
                        cc[hor & (zw >= 0.03)] = 2
                        cc[hor & (zw < 0.03) & (zw > -0.02)] = 1
                        cc[hor & (zw <= -0.02)] = 0
                        hb = torch.bucketize(zw, torch.tensor([0.03, 0.5, 1.5, 2.5], device=dev)).to(torch.uint8)
                        rcat[i] = (cc.cpu(), hb.cpu())
                pil = Image.open(gt_path(i)).convert("RGB")
                if pil.size != (out.shape[2], out.shape[1]):
                    pil = pil.resize((out.shape[2], out.shape[1]), Image.LANCZOS)
                gt = torch.from_numpy(np.array(pil, np.uint8)).float().permute(2, 0, 1).to(dev) / 255.
                _fn = os.path.splitext(os.path.basename(str(names_t[i])))[0]
                if _fn in set(a.save_frames):
                    _sv = __import__("builtins").__dict__.setdefault("_swap_saved", {})
                    _sv.setdefault(_fn, [("GT", (gt.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))]).append(
                        (vn, (out.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)))
                ft = eot.fail_tiles(gt, out, 48, 0.10, 0.60)
                se = ((out - gt) ** 2).mean(0); m = region[i].to(dev)
                mg = regeo[i].to(dev)
                per[i] = (float(-10 * torch.log10(se.mean().clamp_min(1e-12))), float(ssim_fn(out, gt)),
                          float(lp(out.unsqueeze(0), gt.unsqueeze(0))), ft, float(se[m].sum()), int(m.sum()),
                          float(se[mg].sum()), int(mg.sum()))
                if a.resid_q and a.cat and i in selB:      # ★ 12-05 晚 誤差直方圖（每 0.0005 一格；元素＝每像素每通道，跟 L1／Huber 作用的單位相同）
                    _ae = (out - gt).abs()
                    _cc = rcat[i][0].to(dev); _mg = regeo[i].to(dev)
                    _h = rq.setdefault(vn, torch.zeros(len(CATS) + 1, 2000, dtype=torch.float64, device=dev))
                    _s2 = rq2.setdefault(vn, torch.zeros(len(CATS) + 1, 2000, dtype=torch.float64, device=dev))
                    for _k in range(len(CATS) + 1):
                        _mk = _mg & (_cc == _k) if _k < len(CATS) else _mg
                        if bool(_mk.any()):
                            _v = _ae[:, _mk].reshape(-1).float()
                            _bi = (_v / 0.0005).long().clamp(max=1999)
                            _h[_k] += torch.bincount(_bi, minlength=2000).double()
                            _s2[_k] += torch.bincount(_bi, weights=(_v.double() ** 2), minlength=2000)
                if a.cat and i in selB:
                    cc, hb = rcat[i][0].to(dev), rcat[i][1].to(dev)
                    acc2 = racc.setdefault(vn, np.zeros((len(CATS) + len(HB), 2)))
                    fr = {"psnr": per[i][0], "geo_se": per[i][6], "geo_n": per[i][7]}
                    for k in range(len(CATS)):
                        mk = mg & (cc == k); v_ = [float(se[mk].sum()), int(mk.sum())]
                        acc2[k] += v_; fr[CATS[k]] = v_
                    for k in range(len(HB)):
                        mk = mg & (hb == k); v_ = [float(se[mk].sum()), int(mk.sum())]
                        acc2[len(CATS) + k] += v_; fr[HB[k]] = v_
                    rfr.setdefault(vn, {})[str(names_t[i])] = fr
                elif a.perframe_json and i in selB:
                    rfr.setdefault(vn, {})[str(names_t[i])] = {"psnr": per[i][0], "geo_se": per[i][6], "geo_n": per[i][7]}
                if i in selB:
                    tse = (se * m)[:ny * T, :nx * T].reshape(ny, T, nx, T).sum((1, 3)).reshape(-1)
                    tcn = m[:ny * T, :nx * T].reshape(ny, T, nx, T).sum((1, 3)).reshape(-1).float()
                    bi = tdist[i].to(dev)
                    acc = rbin.setdefault(vn, np.zeros((len(SB) - 1, 2)))
                    for b in range(len(SB) - 1):
                        mb = bi == b
                        acc[b] += [float(tse[mb].sum()), float(tcn[mb].sum())]
            res[vn] = per
            rms[vn] = (ms, int(props["means"].shape[0]))
            model.properties = {k: v[:1] for k, v in props.items()}; del props; torch.cuda.empty_cache()
            print(f"  渲染完 {vn}（{len(need)} 幀）", flush=True)
    if a.save_frames:
        _sv = __import__("builtins").__dict__.get("_swap_saved", {})
        os.makedirs(a.save_dir, exist_ok=True)
        for _fn, lst in _sv.items():
            Image.fromarray(np.concatenate([x for _, x in lst], 1)).save(os.path.join(a.save_dir, f"b{B}_{_fn}.png"))
            print(f"[存圖] {os.path.join(a.save_dir, f'b{B}_{_fn}.png')}：" + "｜".join(n for n, _ in lst), flush=True)
    rps = lambda r, s: -10 * np.log10(max(sum(r[i][4] for i in s) / max(sum(r[i][5] for i in s), 1), 1e-12))
    rpg = lambda r, s: -10 * np.log10(max(sum(r[i][6] for i in s) / max(sum(r[i][7] for i in s), 1), 1e-12))
    for sn, s in sets:
        fa = np.mean([float(region[i].float().mean()) for i in s]); fg = np.mean([float(regeo[i].float().mean()) for i in s])
        print(f"\n=== {sn} ===（本塊區域佔畫面：alpha 定義 {100 * fa:.1f}%、幾何定義 {100 * fg:.1f}%）")
        print(f"{'':<26} {'PSNR':>8} {'SSIM':>7} {'LPIPS':>7} {'失敗tile%':>9} {'ΔPSNR':>7} {'贏的幀':>8} {'本塊區域PSNR':>12} {'Δ區域':>7} {'幾何區域PSNR':>12} {'Δ幾何':>7}")
        b0 = np.array([res["基準（原樣）"][i][0] for i in s]); rb = rps(res["基準（原樣）"], s); gb = rpg(res["基準（原樣）"], s)
        for vn, _ in variants:
            r = res[vn]
            p = np.array([r[i][0] for i in s]); t = np.array([list(r[i][3]) for i in s]).sum(0)
            print(f"{vn:<26} {p.mean():>8.3f} {np.mean([r[i][1] for i in s]):>7.4f} {np.mean([r[i][2] for i in s]):>7.4f} "
                  f"{100 * t[2] / max(t[0], 1):>9.2f} {p.mean() - b0.mean():>+7.3f} {int((p > b0 + 1e-6).sum()):>4}/{len(s)} "
                  f"{rps(r, s):>12.3f} {rps(r, s) - rb:>+7.3f} {rpg(r, s):>12.3f} {rpg(r, s) - gb:>+7.3f}")
    # 本塊區域依離接縫距離分組（第 B 塊視角）
    labs = [f"{SB[b]:.2f}~{SB[b + 1]:.2f}" if SB[b + 1] < 5 else f">{SB[b]:.2f}" for b in range(len(SB) - 1)]
    b0 = rbin["基準（原樣）"]
    print(f"\n=== 本塊區域 PSNR 依離接縫距離（內部格距；0＝接縫上）===")
    print(f"{'':<26} " + " ".join(f"{l:>11}" for l in labs))
    print(f"{'（像素佔比）':<26} " + " ".join(f"{100 * b0[b, 1] / max(b0[:, 1].sum(), 1):>10.1f}%" for b in range(len(SB) - 1)))
    for vn, _ in variants:
        r = rbin[vn]
        cells = []
        for b in range(len(SB) - 1):
            ps = -10 * np.log10(max(r[b, 0] / max(r[b, 1], 1), 1e-12)); p0 = -10 * np.log10(max(b0[b, 0] / max(b0[b, 1], 1), 1e-12))
            cells.append(f"{ps:>6.2f}({ps - p0:+.2f})" if r[b, 1] > 0 else f"{'—':>11}")
        print(f"{vn:<26} " + " ".join(cells))
    if a.cat and racc:
        ref = a.delta_ref if a.delta_ref in racc else "基準（原樣）"
        r0 = racc[ref]
        ps_ = lambda r, k: -10 * np.log10(max(r[k, 0] / max(r[k, 1], 1), 1e-12))
        cols = CATS + HB
        print(f"\n=== 幾何區域依物件類別／高度帶的 PSNR（第 {B} 塊視角；分類用基準合併模型的渲染法線＋世界高度；Δ 對「{ref}」）===")
        print(f"{'':<26} " + " ".join(f"{c:>13}" for c in cols))
        print(f"{'（像素佔比）':<26} " + " ".join(f"{100 * r0[k, 1] / max(r0[:len(CATS), 1].sum(), 1):>12.1f}%" for k in range(len(cols))))
        for vn, _ in variants:
            r = racc[vn]
            print(f"{vn:<26} " + " ".join((f"{ps_(r, k):>6.2f}({ps_(r, k) - ps_(r0, k):+.3f})" if r[k, 1] > 0 else f"{'—':>13}") for k in range(len(cols))))
    if a.resid_q and rq:
        print(f"\n=== 誤差 |渲染 − GT| 分布（第 {B} 塊視角、幾何區域；元素＝每像素每通道，色值 0～1；格寬 0.0005）===")
        _ed = torch.arange(1, 2001, dtype=torch.float64) * 0.0005
        for vn, _ in variants:
            if vn not in rq:
                continue
            print(f"== {vn}")
            print(f"  {'類別':<6} {'元素數':>13} {'50%':>7} {'80%':>7} {'90%':>7} {'95%':>7} {'99%':>7} {'平均':>7}  {'<0.025':>7} {'<0.08':>7} {'<0.20':>7}  {'|e|>0.2 佔Σe²':>13}")
            for _k in range(len(CATS) + 1):
                h = rq[vn][_k].cpu(); e2 = rq2[vn][_k].cpu(); n = float(h.sum())
                if n <= 0:
                    continue
                cdf = h.cumsum(0) / n
                qv = [float(_ed[int(torch.searchsorted(cdf, torch.tensor(q, dtype=torch.float64)))]) for q in (0.5, 0.8, 0.9, 0.95, 0.99)]
                mean = float((h * (_ed - 0.00025)).sum() / n)
                below = [float(cdf[int(round(t / 0.0005)) - 1]) for t in (0.025, 0.08, 0.20)]
                big = float(e2[400:].sum() / e2.sum().clamp_min(1e-30))
                nm = CATS[_k] if _k < len(CATS) else '全部'
                print(f"  {nm:<6} {int(n):>13,} " + " ".join(f'{x:>7.4f}' for x in qv) + f" {mean:>7.4f}  " + " ".join(f'{100 * x:>6.1f}%' for x in below) + f"  {100 * big:>12.1f}%")
    if a.perframe_json:
        import json
        os.makedirs(os.path.dirname(a.perframe_json) or ".", exist_ok=True)
        json.dump(rfr, open(a.perframe_json, "w"), ensure_ascii=False)
        print(f"[逐幀] {a.perframe_json}", flush=True)
    print(f"\n=== 渲染時間（換塊後合併模型，第 {B} 塊視角；⚠ 獨佔整卡才可比）===")
    print(f"{'':<26} {'N':>12} {'ms/幀':>8} {'中位':>8} {'FPS':>7} {'相對基準':>9}")
    m0 = np.mean(rms["基準（原樣）"][0])
    for vn, _ in variants:
        w, n = rms[vn]
        print(f"{vn:<26} {n:>12,} {np.mean(w):>8.2f} {np.median(w):>8.2f} {1e3 / np.mean(w):>7.1f} {np.mean(w) / m0 - 1:>+8.1%}")


if __name__ == "__main__":
    main()
