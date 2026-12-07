"""12-07 使用者「跑實驗看海面多浮塊是否會拖累訓練、造成資源浪費（要放進痛點）」。
同一塊的幾個模型（完整方法／拿掉海面機制／CityGS），量海面上空的浮塊：
  CPU：浮塊顆數與佔全部顆數的比例、Σo·面積（定義同 tools/probe/sea_opacity_nosfm_1106.py：4 m 格 3x3 鄰域沒有可靠 SfM 或格內 SfM 中位在海平面 ±1 m、
       扣高樓格、高於海平面 5 m、o > 0.02；塊內與塊外都算——訓練時兩者都要算繪、都佔記憶體）
  GPU（--gpu）：在這塊的訓練視角（均勻抽 --ncam 台，相機一律取自 --cams_from 的 ckpt）上，同一個模型「全部」對「拿掉浮塊」：
       前向、前向＋反向時間（CUDA event 中位）、Σtiles（光柵器分箱工作量）、浮塊單獨算繪時 alpha > 0.5 的畫面比例（浮塊遮住多少訓練畫面）
用法（lab）：python tools/probe/sea_floater_cost_1207.py --block 1 --cams_from 'outputs/lab/fs1207_final/blocks/block_1/checkpoints/*.ckpt' \
  --ckpt 'full=outputs/lab/fs1207_final/blocks/block_1/checkpoints/*.ckpt' --ckpt 'nosea=outputs/lab/sea1207_nosea/blocks/block_1/checkpoints/*.ckpt' \
  --ckpt 'citygs=../cityGS_origin/outputs/citygsv2_mc_aerial_sh2_trim/blocks/block_1/checkpoints/*.ckpt' [--gpu] --json logs/seacost1207/b1.json"""
import argparse, glob, json, os, sys
import numpy as np, torch
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
sys.path.insert(0, ".")
from internal.utils.colmap import read_points3D_binary
from internal.utils.citygs_partitioning_utils import PartitionCoordinates, CityGSPartitioning

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, required=True); ap.add_argument("--ckpt", action="append", required=True)
ap.add_argument("--cams_from", default=None); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--ncam", type=int, default=16); ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--json", default=None)
a = ap.parse_args(); B = a.block
D = "data/matrix_city/aerial/train/block_all"
p = torch.load(f"{D}/partition/partitions-dim_4_4_visibility_0.08/partitions.pt", map_location="cpu", weights_only=False)
pc = PartitionCoordinates(id=p["partition_coordinates"]["id"], xy=p["partition_coordinates"]["xy"])
bb0 = pc.get_bounding_boxes(p["scene_config"]["partition_size"], enlarge=0.)
Rt = p["extra_data"]["rotation_transform"][:3, :3].double()
inb = lambda x: CityGSPartitioning.is_in_bounding_boxes(bounding_boxes=bb0, coordinates=(torch.from_numpy(x).double() @ Rt.T)[:, :2])[B].numpy()
pts = read_points3D_binary(f"{D}/sparse/0/points3D.bin")
P = np.stack([q.xyz for q in pts.values()]); ERR = np.array([q.error for q in pts.values()]); TRK = np.array([len(q.image_ids) for q in pts.values()]); del pts
S = P[(TRK >= 3) & (ERR < 1.5)]
e = np.arange(-0.10, 0.0501, 0.001); h, _ = np.histogram(S[:, 2], bins=e); hs = np.convolve(h, np.ones(5) / 5, mode="same")
ZS = e[[i for i in range(2, len(hs) - 2) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] >= 0.02 * hs.max()][0]] + 0.0005
def cellmed(cell):
    o0 = np.floor(S[:, :2].min(0) / cell).astype(int) - 2; ci = np.floor(S[:, :2] / cell).astype(int) - o0; shp = tuple(ci.max(0) + 3)
    cid = ci[:, 0] * shp[1] + ci[:, 1]; o = np.lexsort((S[:, 2], cid)); u, f, c = np.unique(cid[o], return_index=True, return_counts=True)
    med = np.full(shp[0] * shp[1], np.nan); med[u] = S[o, 2][f + c // 2]; return o0, shp, med.reshape(shp)
def look(x, cell, o0, shp, grid):
    ci = np.floor(x[:, :2] / cell).astype(int) - o0; ok = (ci[:, 0] >= 0) & (ci[:, 0] < shp[0]) & (ci[:, 1] >= 0) & (ci[:, 1] < shp[1])
    r = np.full(len(x), np.nan); r[ok] = grid[ci[ok, 0], ci[ok, 1]]; return r
G4 = cellmed(0.04); _o0, _shp, _med = G4
NOSFM = (~(maximum_filter(np.isfinite(_med).astype(np.uint8), size=3) > 0)).astype(float)
o10 = np.floor(S[:, :2].min(0) / 0.1).astype(int) - 2; ci10 = np.floor(S[:, :2] / 0.1).astype(int) - o10; shp10 = tuple(ci10.max(0) + 3)
top = np.full(shp10, -1e9); np.maximum.at(top, (ci10[:, 0], ci10[:, 1]), S[:, 2]); TALL = maximum_filter((top > 1.0).astype(np.uint8), size=3).astype(float)

def floater_mask(m, o):
    sm = look(m, 0.04, *G4); nos = look(m, 0.04, _o0, _shp, NOSFM) > 0; tl = look(m, 0.1, o10, shp10, TALL) > 0
    return ~tl & ((np.isfinite(sm) & (np.abs(sm - ZS) < 0.01)) | nos) & (m[:, 2] > ZS + 0.05) & (o > 0.02)

out = {"block": B, "sea_level": float(ZS), "models": {}}
print(f"b{B}｜海平面 {ZS * 100:.1f} m｜浮塊＝海面上方 5 m 以上、o > 0.02（同 sea_opacity_nosfm_1106）", flush=True)
cams = None
if a.gpu:
    dev = torch.device("cuda")
    from internal.utils.gaussian_model_loader import GaussianModelLoader
    cf = sorted(glob.glob(a.cams_from))[-1]; ck = torch.load(cf, map_location="cpu", weights_only=False); dmh = ck["datamodule_hyper_parameters"]; pcfg = dmh["parser"]; del ck
    train = pcfg.instantiate(path=dmh["path"], output_path=os.path.dirname(os.path.dirname(cf)), global_rank=0).get_outputs().train_set
    idx = np.linspace(0, len(train) - 1, min(a.ncam, len(train))).round().astype(int)
    cams = [train.cameras[int(i)].to_device(dev) for i in idx]
    print(f"訓練相機 {len(train)} 台（抽 {len(cams)} 台，取自 {cf}）", flush=True)
    def cuda_ms(fn):
        fn(); torch.cuda.synchronize(); ts = []
        for _ in range(a.repeat):
            s, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s.record(); fn(); e_.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e_))
        return float(np.median(ts))

for spec in a.ckpt:
    lab, pat = spec.split("=", 1); fs = sorted(glob.glob(pat))
    if not fs: print(f"[{lab}] 找不到 {pat}"); continue
    f = fs[-1]; sd = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
    m = sd["gaussian_model.gaussians.means"].double().numpy(); o = torch.sigmoid(sd["gaussian_model.gaussians.opacities"].float()).reshape(-1).numpy()
    sc = torch.exp(sd["gaussian_model.gaussians.scales"].float()).numpy(); del sd
    fl = floater_mask(m, o); IN = inb(m)
    area = lambda s: float((o[s] * 2 * np.pi * sc[s, 0] * sc[s, 1]).sum() * 1e4)
    r = {"ckpt": f, "N": int(len(m)), "N_inbox": int(IN.sum()), "float_N": int(fl.sum()), "float_N_inbox": int((fl & IN).sum()),
         "float_frac": float(fl.mean()), "float_area_m2": area(fl), "float_area_inbox_m2": area(fl & IN)}
    print(f"[{lab}] N {r['N']:,}｜浮塊 {r['float_N']:,} 顆（{100 * r['float_frac']:.2f}%；塊內 {r['float_N_inbox']:,}）｜Σo·面積 {r['float_area_m2']:,.0f} m²（塊內 {r['float_area_inbox_m2']:,.0f}）", flush=True)
    if a.gpu:
      try:
        model, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(f, device=dev, eval_mode=False, pre_activate=False)
        orig = {k: v.detach() for k, v in model.properties.items()}; bg = torch.zeros(3, device=dev)
        keep = torch.from_numpy(~fl).to(dev); only = torch.from_numpy(fl).to(dev)
        def setp(mk, grad=True): model.properties = {k: torch.nn.Parameter(v[mk].clone(), requires_grad=grad) for k, v in orig.items()}
        res = {}
        for vn, mk in (("all", torch.ones_like(keep)), ("no_float", keep)):
            setp(mk); torch.cuda.empty_cache(); fw, fb, tl = [], [], []
            for c in cams:
                def f0():
                    with torch.no_grad(): return renderer(c, model, bg_color=bg)
                oo = f0(); t = oo.get("tiles"); tl.append(float(t.double().sum()) if t is not None else float("nan")); gt = torch.rand_like(oo["render"])
                def f1():
                    q = renderer(c, model, bg_color=bg); torch.abs(q["render"] - gt).mean().backward()
                    for pp in model.properties.values(): pp.grad = None
                fw.append(cuda_ms(f0)); fb.append(cuda_ms(f1))
            res[vn] = {"fwd_ms": float(np.mean(fw)), "fwdbwd_ms": float(np.mean(fb)), "tiles_M": float(np.mean(tl) / 1e6)}
        cov = []
        if int(only.sum()) > 0:
            setp(only, False)
            with torch.no_grad():
                for c in cams: cov.append(float((renderer(c, model, bg_color=bg)["rend_alpha"] > 0.5).float().mean()))
        r["gpu"] = res; r["float_cover_mean"] = float(np.mean(cov)) if cov else 0.0; r["float_cover_max"] = float(np.max(cov)) if cov else 0.0
        A, Z = res["all"], res["no_float"]
        print(f"   全部：fwd {A['fwd_ms']:.1f} ms、fwd+bwd {A['fwdbwd_ms']:.1f} ms、Σtiles {A['tiles_M']:.2f} M｜拿掉浮塊：fwd {Z['fwd_ms']:.1f}、fwd+bwd {Z['fwdbwd_ms']:.1f}、Σtiles {Z['tiles_M']:.2f}"
              f" => 浮塊佔 fwd+bwd {100 * (1 - Z['fwdbwd_ms'] / A['fwdbwd_ms']):.1f}%、Σtiles {100 * (1 - Z['tiles_M'] / A['tiles_M']):.1f}%｜浮塊遮住訓練畫面（alpha>0.5）平均 {100 * r['float_cover_mean']:.1f}%、最多 {100 * r['float_cover_max']:.1f}%", flush=True)
        del model, renderer, orig; torch.cuda.empty_cache()
      except Exception as ex:
        print(f"   ⚠ GPU 量測失敗：{type(ex).__name__}: {ex}", flush=True); r["gpu_error"] = str(ex)
    out["models"][lab] = r
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True); json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
if a.json:
    os.makedirs(os.path.dirname(a.json), exist_ok=True); json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
