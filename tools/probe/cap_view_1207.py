"""12-07 使用者：「方法（三）的逐貢獻深度上限圖可以在真實訓練影像上畫」「消融（一）有無深度上限的圖可以用真實影像畫在上面」。
同一塊、同一批訓練視角，兩個模型（拿掉深度上限／完整方法，12-04 消融那一對）：
  逐像素 W＝落在校正深度表面後方（上限 margin 1%）的貢獻 ΣT·α（光柵器 rend_capw，與訓練時深度上限 loss 用的同一個量）；
  上限只套在「校正深度躺平（|n_z| > 0.8）且在塊外遮罩 A 內」的像素（同訓練的 cmflat）。
  先用 --stride 掃訓練相機，挑「拿掉上限的模型 ΣW 減完整方法 ΣW」最大的 --top 台，存：GT 影像、躺平遮罩、兩個模型的 W 圖與算繪 RGB；
  每台再挑一個躺平像素（拿掉上限的 W 平滑後最大處），用 Python 逐顆算那條光線上的 2DGS 交點（深度、alpha、T·α）＝光線剖面。
只渲染、不訓練；GPU。輸出 <out>/cap_view_<塊>_<序>.npz、<out>/summary.json。
用法（lab）：PYTHONPATH=/root/rast_alt/bwc1206 python tools/probe/cap_view_1207.py --block 1 \
   --base 'outputs/lab/fs1130_nol2/blocks/block_1/checkpoints/*.ckpt' \
   --models nocap='outputs/lab/st1204_nocap/blocks/block_1/checkpoints/*.ckpt' full='outputs/lab/fs1130_nol2/blocks/block_1/checkpoints/*.ckpt' --out logs/capview1207"""
import argparse, glob, json, os, sys
import numpy as np, torch
from PIL import Image
from scipy.ndimage import uniform_filter
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from internal.utils.gaussian_model_loader import GaussianModelLoader
from make_cap_masks import world_normals

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, required=True); ap.add_argument("--base", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=6); ap.add_argument("--top", type=int, default=4)
ap.add_argument("--margin", type=float, default=0.01)
ap.add_argument("--depth_dir", default="estimated_depths_tri"); ap.add_argument("--rel_dir", default="estimated_depths_tri_rel"); ap.add_argument("--scale_name", default="estimated_depth_scales_tri")
a = ap.parse_args(); dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)

base_ck = sorted(glob.glob(a.base))[-1]
_, renderer, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(base_ck, device=dev, eval_mode=True)
for f in ("absgrad_gate", "bwd_sat_skip", "bwd_reduce", "record_reduce", "tile_cull", "lean_train", "skip_unscored_pixels", "trim_running_vc"):
    if hasattr(renderer, f): setattr(renderer, f, False)
ck = torch.load(base_ck, map_location="cpu", weights_only=False); dmh = ck["datamodule_hyper_parameters"]; mcfg = ck["hyper_parameters"].get("metric")
mask_dir = getattr(getattr(mcfg, "init_args", mcfg), "block_mask_dir", "") or ""; del ck
parser = dmh["parser"]
if getattr(parser, "points_from", None) == "ply": parser.points_from = "random"
parser.depth_dir = a.depth_dir; parser.depth_scale_name = a.scale_name; parser.depth_rel_dir = a.rel_dir
ts = parser.instantiate(path=dmh["path"], output_path="/tmp", global_rank=0).get_outputs().train_set
cams = ts.cameras; names = list(ts.image_names)
print(f"b{a.block}｜訓練相機 {len(names)}｜遮罩 {mask_dir or '沒有'}", flush=True)

def prior_and_mask(i, H, W):
    d = ts.extra_data_processor(ts.extra_data[i]) if ts.extra_data[i] is not None else None
    if isinstance(d, tuple): d = d[0]
    if d is None: return None, None
    inv = torch.nn.functional.interpolate(d.reshape(d.shape[-2:]).float()[None, None], size=(H, W), mode="nearest")[0, 0].to(dev)
    A = torch.ones(H, W, dtype=torch.bool, device=dev)
    if mask_dir:
        mp = os.path.join(mask_dir, os.path.basename(str(names[i])))
        if os.path.exists(mp):
            A = torch.nn.functional.interpolate(torch.from_numpy(np.array(Image.open(mp)))[None, None].float(), size=(H, W), mode="nearest")[0, 0].to(dev) == 1
    return inv, A

def flat_mask(inv, cam):
    R = cam.R.detach().cpu().numpy().astype(np.float64)
    n, ok = world_normals(inv.detach().cpu().numpy(), float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy), 1.0, 1.0, R)
    return torch.from_numpy(ok & (np.abs(n[..., 2]) > 0.8)).to(dev)

models = {}
for sp in a.models:
    lab, pat = sp.split("=", 1); f = sorted(glob.glob(pat))[-1]
    m, _, _ = GaussianModelLoader.initialize_model_and_renderer_from_checkpoint_file(f, device=dev, eval_mode=True); models[lab] = (m, f)
    print(f"[{lab}] {f}｜N {m.get_xyz.shape[0]:,}", flush=True)
labs = list(models); L0, L1 = labs[0], labs[-1]
bg = torch.zeros(3, device=dev)

def render(m, cam, cap):
    with torch.no_grad():
        o = renderer(cam, m, bg_color=bg, _depth_cap=cap)
    return o

# ---- 掃描挑視角 ----
scores = []
for i in range(0, len(names), max(1, a.stride)):
    cam = cams[i].to_device(dev); H, W = int(cam.height), int(cam.width)
    inv, A = prior_and_mask(i, H, W)
    if inv is None: continue
    fl = flat_mask(inv, cam) & A & (inv > 1e-6)
    if int(fl.sum()) < 0.05 * H * W: continue
    cap = torch.where(fl, inv / (1.0 + a.margin), torch.zeros_like(inv)).contiguous()
    w = {l: float(render(models[l][0], cam, cap)["rend_capw"].reshape(H, W)[fl].sum()) for l in labs}
    scores.append((w[L0] - w[L1], i, w, float(fl.float().mean())))
scores.sort(reverse=True)
print(f"掃了 {len(scores)} 台；前 {a.top}：" + "；".join(f"{os.path.basename(str(names[i]))} Δ{d:,.0f}" for d, i, _, _ in scores[:a.top]), flush=True)

def quat_rot(q):
    q = q / q.norm(dim=1, keepdim=True); w, x, y, z = q.unbind(1)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)   # [N,3,3]，行＝軸

@torch.no_grad()
def ray_profile(m, cam, px, py):
    """一條光線上逐顆 2DGS 交點（照光柵器：中心深度排序、rho＝min(rho3d, rho2d)、alpha＝min(.99, o·e^{-rho/2})、alpha < 1/255 跳過）。"""
    Rw = cam.R.to(dev).float(); Tw = cam.T.to(dev).float(); o = -Rw.T @ Tw
    dc = torch.tensor([(px + 0.5 - float(cam.cx)) / float(cam.fx), (py + 0.5 - float(cam.cy)) / float(cam.fy), 1.0], device=dev); d = Rw.T @ dc
    mu = m.get_xyz.float(); sc = m.get_scaling.float()[:, :2]; op = m.get_opacity.float().reshape(-1); Rq = quat_rot(m.get_rotation.float())
    tu, tv, nn = Rq[:, :, 0], Rq[:, :, 1], Rq[:, :, 2]
    den = nn @ d; ok = den.abs() > 1e-8
    t = ((mu - o) * nn).sum(1) / torch.where(ok, den, torch.ones_like(den))
    x = o + t[:, None] * d; r = x - mu
    u = (r * tu).sum(1) / sc[:, 0].clamp_min(1e-12); v = (r * tv).sum(1) / sc[:, 1].clamp_min(1e-12); rho3 = u * u + v * v
    zc = mu @ Rw.T + Tw                                                   # 中心的相機座標
    pu = float(cam.fx) * zc[:, 0] / zc[:, 2].clamp_min(1e-9) + float(cam.cx); pv = float(cam.fy) * zc[:, 1] / zc[:, 2].clamp_min(1e-9) + float(cam.cy)
    rho2 = 2.0 * ((pu - (px + 0.5)) ** 2 + (pv - (py + 0.5)) ** 2)
    rho = torch.minimum(rho3, rho2); al = torch.clamp(op * torch.exp(-0.5 * rho), max=0.99)
    keep = ok & (t > 0) & (zc[:, 2] > 0.01) & (al >= 1 / 255)
    idx = torch.nonzero(keep).reshape(-1); idx = idx[torch.argsort(zc[idx, 2])]
    al_s = al[idx]; T = torch.cumprod(torch.cat([torch.ones(1, device=dev), 1 - al_s[:-1]]), 0); w = T * al_s
    zint = (x[idx] @ Rw.T + Tw)[:, 2]
    live = T > 1e-4
    return {"zc": zc[idx, 2][live].cpu().numpy(), "zi": zint[live].cpu().numpy(), "alpha": al_s[live].cpu().numpy(), "w": w[live].cpu().numpy(),
            "nz": nn[idx][live, 2].abs().cpu().numpy()}

summ = {"block": a.block, "margin": a.margin, "models": {l: models[l][1] for l in labs}, "views": []}
for k, (dlt, i, w, frac) in enumerate(scores[:a.top]):
    cam = cams[i].to_device(dev); H, W = int(cam.height), int(cam.width)
    inv, A = prior_and_mask(i, H, W); fl = flat_mask(inv, cam) & A & (inv > 1e-6)
    cap = torch.where(fl, inv / (1.0 + a.margin), torch.zeros_like(inv)).contiguous()
    try:
        gtimg = np.array(Image.open(str(ts.image_paths[i])).convert("RGB").resize((W, H), Image.BILINEAR))
    except Exception:
        gtimg = np.zeros((H, W, 3), np.uint8)
    rec = {"gt": gtimg, "flat": fl.cpu().numpy(), "A": A.cpu().numpy(), "inv": inv.cpu().numpy().astype(np.float32)}
    for l in labs:
        oo = render(models[l][0], cam, cap)
        rec[f"W_{l}"] = oo["rend_capw"].reshape(H, W).cpu().numpy().astype(np.float32)
        rec[f"rgb_{l}"] = (oo["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    sm = uniform_filter(np.where(rec["flat"], rec[f"W_{L0}"] - rec[f"W_{L1}"], 0), 15)
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
    rec["px"] = np.array([px, py]); rec["zcap"] = np.array([1.0 / float(inv[py, px]) * (1 + a.margin)])
    for l in labs:
        pr = ray_profile(models[l][0], cam, int(px), int(py))
        for kk, vv in pr.items(): rec[f"ray_{l}_{kk}"] = vv
    np.savez_compressed(f"{a.out}/cap_view_{a.block}_{k}.npz", **rec)
    fsum = float(fl.sum())
    v = {"k": k, "name": os.path.basename(str(names[i])), "flat_frac": frac, "pixel": [int(px), int(py)], "zcap": float(rec["zcap"][0]),
         "meanW_flat": {l: float(rec[f"W_{l}"][rec["flat"]].sum() / max(fsum, 1)) for l in labs},
         "ray_behind": {l: float(rec[f"ray_{l}_w"][rec[f"ray_{l}_zi"] > rec["zcap"][0]].sum()) for l in labs}}
    summ["views"].append(v)
    print(f"[{k}] {v['name']} 躺平 {100 * frac:.0f}%｜每個躺平像素平均落後貢獻 " + "、".join(f"{l} {v['meanW_flat'][l]:.3f}" for l in labs)
          + f"｜剖面像素 ({px},{py}) 上限深度 {v['zcap']:.4f}，後方貢獻 " + "、".join(f"{l} {v['ray_behind'][l]:.3f}" for l in labs), flush=True)
json.dump(summ, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
