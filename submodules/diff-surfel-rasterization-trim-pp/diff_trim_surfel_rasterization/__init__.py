#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple, Optional
import torch.nn as nn
import torch
from . import _C

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
    sh_rest=None,
    sh_adam=None,
    surf_tex=None,
    surf_thick=None,
    removal_acc=None,
):
    # ★ 2026-11-29 removal_acc＝移除影響 R 的逐顆累加器 [N] float32（None＝關；只在 backward 的 lean 路徑累加；不可微）
    # ★ 2026-11-29 surf_thick＝固定厚度 [N, 4]＝(Cu, Cv, Cw, s_w)（None＝關；見 cuda_rasterizer/auxiliary.h thickRho；renderer 算、可微）
    # ★ 2026-11-28 surf_tex＝面內亮度漸變 [N, 2]（None＝關；見 cuda_rasterizer/forward.cu g_tex）
    # ★ 2026-10-24 sh_rest 非 None => SH 分開存放（sh＝dc (N,1,3)、sh_rest＝(N,M-1,3)，省掉每步的 torch.cat）；
    #   sh_adam＝(m_dc, v_dc, m_rest, v_rest, acc_rest 或 None, hp, 驗證 dict 或 None) => SH 的 Adam 在 backward 裡就地做完
    #   （不回傳 SH 梯度；hp＝CPU float32 [b1, 1-b1, b2, 1-b2, eps, ss_dc, bc2s_dc, ss_rest, bc2s_rest, apply_rest, 驗證]）。見 cuda_rasterizer/sh_adam.h
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        sh_rest,
        sh_adam,
        surf_tex,
        surf_thick,
        removal_acc,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        sh_rest=None,
        sh_adam=None,
        surf_tex=None,
        surf_thick=None,
        removal_acc=None,
    ):
        if surf_tex is not None and surf_thick is not None:
            raise ValueError("面內亮度漸變（surf_tex）與固定厚度（surf_thick）不能同時開")
        if sh_rest is None:
            sh_rest = _empty_like_dev(means3D)

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.pp_shifty,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.record_transmittance,
            raster_settings.debug,
            raster_settings.exact_conic_aabb,
            (3 | (1024 if getattr(raster_settings, "t_sat_1e3", False) else 0) | (2048 if getattr(raster_settings, "t_sat_1e5", False) else 0)) if getattr(raster_settings, "audit_tiles", False) else (   # audit 也吃飽和門檻（11-08）
                (1 if getattr(raster_settings, "lean_render", False) else 0)
                | (4 if getattr(raster_settings, "record_reduce", False) else 0)
                | (8 if getattr(raster_settings, "tile_cull", False) else 0)
                # ★ 2026-10-16 bit4 = 配對貢獻 bit（forward 的 lean 訓練記；其他 mode 填全 1 => 等同沒開）
                | (16 if getattr(raster_settings, "bwd_pair_bit", False) else 0)
                # ★ 2026-10-16 bit5 = 訓練中累加 V/C（lean 訓練 forward 順便填 transmittance＝Σ T·α、num_covered＝覆蓋數）
                | (32 if getattr(raster_settings, "train_record", False) else 0)
                # ★ 2026-10-19 bit6 = dist 版 lean（訓練 forward 多算 distortion 通道；forward.cu MODE 5）
                | (64 if getattr(raster_settings, "lean_dist", False) else 0)
                # ★ 2026-11-05 bit7 = 訓練中累加 V/C 走 warp 先加總（forward.cu WACC；需 train_record）
                | (128 if getattr(raster_settings, "train_record_warp", False) else 0)
                # ★ 2026-11-07 bit8 = record 模式累加 Σ T（到達該顆的穿透率）而不是 Σ T*alpha（逐顆可見度；forward.cu g_record_T）
                | (256 if getattr(raster_settings, "record_T", False) else 0)
                # ★ 2026-11-07 bit9 = alpha 上限 0.999（原 0.99；backward 旗標 bit7 同步）
                | (512 if getattr(raster_settings, "alpha_999", False) else 0)
                # ★ 2026-11-08 bit10 = 飽和門檻 1e-3（原 1e-4；backward 不用旗標）
                | (1024 if getattr(raster_settings, "t_sat_1e3", False) else 0)
                # ★ 2026-11-08 bit11 = 飽和門檻 1e-5（被蓋住的顆粒也拿得到梯度；bit10 優先）
                | (2048 if getattr(raster_settings, "t_sat_1e5", False) else 0)
                # ★ 2026-11-16 bit12 = A-1 逐 warp 精確支撐盒跳過（lean 與非 record 的完整路徑；渲染逐位元相同）
                | (4096 if getattr(raster_settings, "skip_box", False) else 0)
                # ★ 2026-11-16 bit13 = A-3 配對位元存 8 個 warp 的遮罩（需 bwd_pair_bit；forward 寫、backward 逐 warp 跳）
                | (8192 if getattr(raster_settings, "pair_bit_warp", False) else 0)
                # ★ 2026-11-21 bit14 = 反單應交點（forward MODE 1；backward 同步 bit10）
                | (16384 if getattr(raster_settings, "inv_homog", False) else 0)
                # ★ 2026-11-21 bit15 = 精確支撐 vs 像素條（需 skip_box 與 inv_homog；forward MODE 1；渲染逐位元相同）
                | (32768 if getattr(raster_settings, "exact_strip_cull", False) else 0)
                # ★ 2026-11-27 bit16 = V/C 成本只算實際評估的配對（精確盒／幾何遮罩跳過的不算）；bit17 = V/C 價值只算計分像素（pix_skip 當價值遮罩、不略過渲染）
                | (65536 if getattr(raster_settings, "vc_cost_exact", False) else 0)
                | (131072 if getattr(raster_settings, "vc_value_mask", False) else 0)
                # ★ 2026-11-29 bit18 = alpha 上限 1（1−1e-6）＋飽和的那一顆混合完才停（backward 旗標 bit13 同步）
                | (262144 if getattr(raster_settings, "alpha_one", False) else 0)
                # ★ 2026-12-05 bit19 = 飽和門檻 1e-2；bit20 = 飽和的那一顆混合完才停（alpha 上限不變；放寬門檻時必開，否則不透明面元會整顆被丟掉）
                | (524288 if getattr(raster_settings, "t_sat_1e2", False) else 0)
                | (1048576 if getattr(raster_settings, "incl_last", False) else 0)),
            sh_rest,
            # ★ 2026-11-05 逐像素不計分遮罩（uint8 H*W，1＝略過；只在 lean 訓練 forward 生效）；None＝空張量＝不略過
            (getattr(raster_settings, "pix_skip", None) if getattr(raster_settings, "pix_skip", None) is not None
             else _empty_u8_dev(means3D)),
        )

        # ★ 2026-11-11 逐貢獻深度上限：只在這一次 forward 期間把上限圖交給光柵器（裝置端全域指標），結束就清掉
        #   => 其他渲染（驗證、trim record、別的相機）不會讀到它。backward 再設一次（raster_settings 存在 ctx 裡，張量活得到那時）。
        _cap = _depth_cap_of(raster_settings)
        if _cap is not None:
            _C.set_depth_cap(_cap)
        # ★ 2026-11-11 逐顆累加「落在上限後面的 T·α」／「有上限像素上的 T·α」（只在有上限圖的這一次 forward；backward 不用）
        _acc = _depth_cap_acc_of(raster_settings, means3D) if _cap is not None else None
        if _acc is not None:
            _C.set_depth_cap_acc(_acc[0], _acc[1])
        # ★ 2026-11-28 面內亮度漸變：只在這一次 forward 期間設定（backward 再設一次）
        if surf_tex is not None:
            surf_tex = surf_tex.contiguous()
            _C.set_surf_tex(surf_tex, _empty_like_dev(means3D))
        # ★ 2026-11-29 固定厚度：只在這一次 forward 期間設定（backward 用同一個外擴緩衝再設一次）
        _thk_ext = None
        if surf_thick is not None:
            if getattr(raster_settings, "tile_cull", False):
                raise ValueError("固定厚度不支援 tile_cull（剔除判準沒算厚度）")
            surf_thick = surf_thick.detach().contiguous().float()
            _thk_ext = torch.zeros((surf_thick.shape[0], 2), dtype=torch.float32, device=surf_thick.device)
            _C.set_surf_thick(surf_thick, _empty_like_dev(means3D), _thk_ext)
        try:
            # Invoke C++/CUDA rasterizer
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer, transmittance, num_covered_pixels, tiles = _C.rasterize_gaussians(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer, transmittance, num_covered_pixels, tiles = _C.rasterize_gaussians(*args)
        finally:
            if _cap is not None:
                _C.set_depth_cap(_empty_like_dev(means3D))
            if _acc is not None:
                _C.set_depth_cap_acc(_empty_like_dev(means3D), _empty_like_dev(means3D))
            if surf_tex is not None:
                _C.set_surf_tex(_empty_like_dev(means3D), _empty_like_dev(means3D))
            if surf_thick is not None:
                _C.set_surf_thick(_empty_like_dev(means3D), _empty_like_dev(means3D), _empty_like_dev(means3D))

        if getattr(raster_settings, "audit_tiles", False):
            # audit：transmittance＝reached_tiles、num_covered_pixels＝useful_tiles、depth＝逐像素 [迴圈次數, tile 配對數, 混合次數]
            return transmittance, num_covered_pixels, radii, depth, tiles
        if raster_settings.record_transmittance:
            return transmittance, num_covered_pixels, radii

        # ★ 2026-10-02 lean_render：幾何 7 通道沒算（只剩 alpha）=> backward 一律走 GEOM=false。
        #   關掉 materialize_grads，沒進 loss 的輸出在 backward 拿到 None 而不是全 0 張量
        #   => 有人把幾何輸出接進 loss 時 grad_depth 不是 None => 在 backward 當場報錯（不靜默算錯）。
        if getattr(raster_settings, "lean_render", False):
            ctx.set_materialize_grads(False)
        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, sh_rest)
        ctx.sh_adam = sh_adam
        ctx.surf_tex = surf_tex
        ctx.surf_thick = surf_thick
        ctx.removal_acc = removal_acc
        ctx.surf_thick_ext = _thk_ext
        # ★ 2026-09-21：`tiles` = 逐顆 tile 數（精確的 binning 成本）。整數張量、不可微，
        #   明確標記以免 autograd 為它建圖。見 rasterizer.h 的長註解。
        if not getattr(raster_settings, "return_tiles", False):
            return color, radii, depth          # 歷史介面：其他 checkout 靠它
        ctx.mark_non_differentiable(tiles)
        if getattr(raster_settings, "train_record", False):
            # ★ 2026-10-16 訓練中累加 V/C：多回傳本步的逐顆 Σ T·α 與覆蓋數（不可微）
            ctx.mark_non_differentiable(transmittance, num_covered_pixels)
            return color, radii, depth, tiles, transmittance, num_covered_pixels
        return color, radii, depth, tiles

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_depth, grad_tiles=None, grad_ta=None, grad_cn=None):
        # grad_tiles 有預設值：`record_transmittance` 分支的 forward 只回傳 3 個值，
        # 兩條路徑的 arity 不同（既有設計；該分支一律在 no_grad 下用）。

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        assert not raster_settings.record_transmittance, 'should not execute backward for calculate transmittance'
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, sh_rest = ctx.saved_tensors
        sh_adam = ctx.sh_adam
        split = sh_rest.numel() > 0
        if sh_adam is not None:
            assert split, "sh_adam 需要 SH 分開存放（sh_rest）"
            # sh_adam＝(m_dc, v_dc, m_rest, v_rest, acc_rest 或 None, hp(11), 驗證用 dict 或 None)
            a_m_dc, a_v_dc, a_m_rest, a_v_rest, a_acc, a_hp = sh_adam[:6]
            if a_acc is None:
                a_acc = _empty_like_dev(means3D)
        else:
            a_m_dc = a_v_dc = a_m_rest = a_v_rest = a_acc = _empty_like_dev(means3D)
            a_hp = _EMPTY_HP

        geom_grad = True
        dst_grad = False
        if getattr(raster_settings, "lean_render", False):
            if grad_depth is not None and getattr(raster_settings, "lean_dist", False):
                # ★ 2026-10-19 dist 版 lean：只有 distortion 通道（6）有算 => 其他通道（深度／alpha／法線／中位深度）不可有梯度
                _other = torch.cat([grad_depth[:6], grad_depth[7:]])
                if torch.count_nonzero(_other) > 0:
                    raise RuntimeError(
                        "lean_dist=True 時只算了 distortion 通道，但深度／alpha／法線／中位深度也被接進了 loss"
                        "（normal／depth 權重 > 0？）=> 關掉 lean")
                dst_grad = True
                grad_depth = grad_depth.contiguous()
            elif grad_depth is not None:
                raise RuntimeError(
                    "lean_render=True 時幾何輸出（深度／法線／distortion，只有 alpha 有算）沒有計算，"
                    "但它們被接進了 loss（normal／dist／depth 權重 > 0？）=> 關掉 lean_render")
            else:
                grad_depth = torch.empty(0, device=means3D.device)
            geom_grad = False
            if grad_out_color is None:
                grad_out_color = torch.zeros((3, raster_settings.image_height, raster_settings.image_width),
                                             device=means3D.device)

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D,
                radii,
                colors_precomp,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                raster_settings.pp_shifty,
                grad_out_color,
                grad_depth,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug,
                # ★ 2026-10-09 int 旗標：bit0 = geom、bit1 = 關 absgrad（absgrad_gate；舊 bool 介面等價於 bit1=0）
                (1 if geom_grad else 0) | (0 if getattr(raster_settings, "absgrad", True) else 2)
                # ★ 2026-10-09 bit2 = 飽和跳過、bit3 = block 內先加總（只在 lean／geom 關時生效，backward.cu renderCUDA_opt）
                | (4 if getattr(raster_settings, "bwd_sat_skip", False) else 0)
                | (8 if getattr(raster_settings, "bwd_reduce", False) else 0)
                # ★ 2026-10-16 bit4 = 用 forward 記的配對貢獻 bit 擠掉無貢獻配對（只在 lean／geom 關時生效）
                | (16 if getattr(raster_settings, "bwd_pair_bit", False) else 0)
                # ★ 2026-10-19 bit5 = dist 版 lean 的 distortion 梯度（backward.cu renderCUDA_opt<DST=true>）
                | (32 if dst_grad else 0)
                # ★ 2026-11-05 bit6 = 上游梯度全 0 的像素不處理（只在 lean／geom 關時生效，backward.cu renderCUDA_opt）
                | (64 if getattr(raster_settings, "bwd_zero_skip", False) else 0)
                # ★ 2026-11-07 bit7 = alpha 上限 0.999（必須與 forward 的 lean bit 512 一致）
                | (128 if getattr(raster_settings, "alpha_999", False) else 0)
                # ★ 2026-11-16 bit8 = A-1 逐 warp 精確支撐盒跳過、bit9 = A-3 逐 warp 配對位元（＋近平面判準跟 forward 一樣）
                | (256 if getattr(raster_settings, "skip_box", False) else 0)
                | (512 if (getattr(raster_settings, "pair_bit_warp", False) and getattr(raster_settings, "bwd_pair_bit", False)) else 0)
                # ★ 2026-11-21 bit10 = 反單應交點（只在 renderCUDA_opt 非 DST；必須與 forward 的 lean bit 16384 一起）
                | (1024 if getattr(raster_settings, "inv_homog", False) else 0)
                # ★ 2026-11-21 bit11 = 幾何配對遮罩（只在 GEOM renderCUDA；opt 路徑用配對位元）
                | (2048 if getattr(raster_settings, "exact_strip_cull", False) else 0)
                # ★ 2026-11-21 晚 bit12 = 反單應的齊次性（#9）：不歸約 Σ g.z，每顆換算時由 Euler 定理補回（需 inv_homog）
                | (4096 if (getattr(raster_settings, "aih_homog", False) and getattr(raster_settings, "inv_homog", False)) else 0)
                # ★ 2026-11-29 bit13 = alpha 上限 1（必須與 forward 的 lean bit 262144 一致）
                | (8192 if getattr(raster_settings, "alpha_one", False) else 0)
                # ★ 2026-11-29 bit14 = 截斷的配對不回傳 G／opacity 梯度（面元核心飽和 opacity_gain > 1 時開）
                | (16384 if getattr(raster_settings, "sat_grad", False) else 0)
                # ★ 2026-12-06 bit15／bit16 = 反向截斷門檻 0.002／0.005（lean 步配對權重 T·α 小於門檻不回傳梯度；渲染不變）
                | (32768 if getattr(raster_settings, "bwd_wcut", 0) == 2 else 0)
                | (65536 if getattr(raster_settings, "bwd_wcut", 0) == 5 else 0),
                sh_rest, a_m_dc, a_v_dc, a_m_rest, a_v_rest, a_acc, a_hp)

        _cap = _depth_cap_of(raster_settings) if geom_grad else None    # ★ 11-11 逐貢獻深度上限：backward 期間再把上限圖交給光柵器
        _cgm = int(getattr(raster_settings, "depth_cap_grad_mode", 0) or 0) if _cap is not None else 0   # ★ 11-13 只補前面
        if _cap is not None:
            _C.set_depth_cap(_cap)
            if _cgm:
                _C.set_depth_cap_grad_mode(_cgm)
        _racc = getattr(ctx, "removal_acc", None)
        if _racc is not None:                             # ★ 11-29 移除影響 R：backward 期間設定、kernel 原子加進去
            _C.set_removal_acc(_racc)
        _thk = getattr(ctx, "surf_thick", None)
        grad_thk = None
        if _thk is not None:                              # ★ 11-29 固定厚度：backward 期間再設一次（同一個外擴緩衝）、累加 dL/dC
            grad_thk = torch.zeros_like(_thk)
            _C.set_surf_thick(_thk, grad_thk, ctx.surf_thick_ext)
        _tex = getattr(ctx, "surf_tex", None)
        grad_tex = None
        if _tex is not None:                              # ★ 11-28 面內亮度漸變：backward 期間再設一次、累加 dL/dg
            grad_tex = torch.zeros_like(_tex)
            _C.set_surf_tex(_tex, grad_tex)
        try:
            # Compute gradients for relevant tensors by invoking backward method
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_sh_rest = _C.rasterize_gaussians_backward(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_bw.dump")
                    print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                    raise ex
            else:
                 grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_sh_rest = _C.rasterize_gaussians_backward(*args)
        finally:
            if _cap is not None:
                _C.set_depth_cap(_empty_like_dev(means3D))
            if _cgm:
                _C.set_depth_cap_grad_mode(0)
            if _tex is not None:
                _C.set_surf_tex(_empty_like_dev(means3D), _empty_like_dev(means3D))
            if _thk is not None:
                _C.set_surf_thick(_empty_like_dev(means3D), _empty_like_dev(means3D), _empty_like_dev(means3D))
            if _racc is not None:
                _C.set_removal_acc(_empty_like_dev(means3D))

        if sh_adam is not None and len(sh_adam) > 6 and isinstance(sh_adam[6], dict):
            sh_adam[6]["g_dc"], sh_adam[6]["g_rest"] = grad_sh, grad_sh_rest
        grads = (
            grad_means3D,
            grad_means2D,
            None if sh_adam is not None else grad_sh,         # Adam 已在 backward 裡做完 => 不回傳 SH 梯度（p.grad 維持 None）
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
            (grad_sh_rest if (split and sh_adam is None) else None),
            None,
            grad_tex,
            grad_thk,
            None,
        )

        return grads

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    record_transmittance: bool
    debug : bool
    pp_shifty : float = 0.0
    # ★ 2026-09-21：精確圓錐不對稱外接盒（見 cuda_rasterizer/auxiliary.h 的長註解）。
    #   **執行期**旗標而非 #define —— lab 三槽平行時 A/B 兩臂要能同時跑，
    #   且誤用編譯期旗標不會報錯（兩邊都吃最後編的那份）。
    exact_conic_aabb : bool = False
    # ⚠⚠ 2026-09-22：`tiles` 必須**可選**。這個套件裝在**共用的 conda 環境**裡，而同一台機器上
    #   還有別的 checkout 在用它（例：`cityGS_origin/` 那份未改動原始碼的官方參考線）。
    #   把回傳從 3 個改成 4 個 => 那份的 `rendered_image, radii, allmap = output` 直接
    #   `ValueError: too many values to unpack`，官方參考線**整條陣亡**（2026-09-22 實際發生）。
    #   ⇒ 預設 False（回傳 3 個，與歷史一致）；要 tiles 的呼叫端自己開。
    #   本修正**只動 Python 包裝層**，C++ 本來就一直回傳 10 個 => **不需要重編**。
    return_tiles : bool = False
    bwd_sat_skip : bool = False   # ★ 2026-10-09 backward 從 tile 內最大的最後貢獻者開始（結果逐位元相同）
    bwd_reduce : bool = False     # ★ 2026-10-09 backward 梯度 block 內先加總再寫全域（只差浮點加總順序）
    bwd_pair_bit : bool = False   # ★ 2026-10-16 forward 記配對貢獻 bit、backward 只處理被混合過的配對（有效配對與順序相同）
    train_record : bool = False   # ★ 2026-10-16 lean 訓練 forward 順便累加逐顆 Σ T·α 與覆蓋數（取代 trim 的全相機 record pass）
    lean_dist : bool = False      # ★ 2026-10-19 dist 版 lean：lean forward 多算 distortion、backward 加它的梯度（需 lean_render）
    absgrad : bool = True   # ★ 2026-10-09：False => backward 不做 absgrad 的 atomicAdd（只有 dL_dmean2D.z 變 0）
    sat_grad : bool = False  # ★ 2026-11-29 截斷（α 頂到上限）的配對不回傳 G／opacity 梯度
    bwd_wcut : int = 0  # ★ 2026-12-06 反向截斷：0＝關、2＝門檻 0.002、5＝0.005（只在 lean 步；渲染不變）
    alpha_one : bool = False  # ★ 2026-11-29 alpha 上限 1（1−1e-6）＋飽和的那一顆混合完才停（使用者「要 1 不是 0.999」）
    alpha_999 : bool = False  # ★ 2026-11-07 alpha 上限 0.999（原 0.99）：一層不透明面元後的顆粒不再被混合
    t_sat_1e3 : bool = False  # ★ 2026-11-08 飽和門檻 1e-3（原 1e-4）：像素早一點停
    t_sat_1e2 : bool = False  # ★ 2026-12-05 飽和門檻 1e-2（Gemini 提案；要配 incl_last）
    incl_last : bool = False  # ★ 2026-12-05 飽和的那一顆混合完才停（不動 alpha 上限）
    t_sat_1e5 : bool = False  # ★ 2026-11-08 飽和門檻 1e-5（原 1e-4）：像素晚一點停，被蓋住的顆粒也拿得到梯度
    record_T : bool = False  # ★ 2026-11-07 record 模式累加 Σ T 而不是 Σ T*alpha（逐顆可見度）
    train_record_warp : bool = False  # ★ 2026-11-05 訓練中累加 V/C 先在 warp 內加總（覆蓋數逐位元相同、V 只差加總順序）
    bwd_zero_skip : bool = False  # ★ 2026-11-05 backward 不處理上游梯度全 0 的像素（塊外遮罩 C 區；梯度只差浮點加總順序）
    pix_skip : Optional[torch.Tensor] = None  # ★ 2026-11-05 lean 訓練 forward 略過的像素（uint8 H*W，1＝略過；C 區）
    # ★ 2026-11-11 逐貢獻深度上限（完整路徑才算；out_others 第 9 個通道 B = Σ T·α·max(z·icap − 1, 0)）：
    #   float32 [H, W] 或 [H*W]，icap＝1／((1+margin)·z_先驗)，0＝該像素不設上限。None＝不算（通道恆為 0、其餘逐位元不變）。
    depth_cap : Optional[torch.Tensor] = None
    # ★ 2026-11-11 逐顆累加（需要 depth_cap）：(bh, tot) 兩個 float32 [P] CUDA 張量，forward 時就地加上
    #   bh[i] += Σ_{像素} T·α（這份貢獻的光線—面元交點深度 > 上限）、tot[i] += Σ_{有上限的像素} T·α。None＝不累加（逐位元不變）。
    depth_cap_acc : Optional[tuple] = None
    # ★ 2026-11-13 規格 3 §4-3：B 的梯度模式（只在 backward、只在有 depth_cap 時作用）。0＝現狀；3＝只補前面（capfc）
    depth_cap_grad_mode : int = 0
    # ★ 2026-10-02：剃除沒人用的計算（見 forward.cu 的 MODE 與 backward.cu 的 GEOM）。
    #   訓練：只算顏色＋alpha、backward 跳過幾何梯度；record（trim pass）：只算 T*alpha 與覆蓋數。
    #   預設 False => 與舊行為完全相同（舊 kernel 的原始碼一字未動，只是多了模板參數）。
    lean_render : bool = False
    # ★ 2026-10-02：純量測（auditCUDA）——每個 (tile, 顆粒) 配對的幾何有效／遮擋可達／逐像素工作量。不可微、不參與訓練。
    audit_tiles : bool = False
    # ★ 2026-10-03：record（trim pass）改成 block 內先加總、每個 (tile,顆粒) 一次 global atomic（forward.cu recordReduceCUDA）
    record_reduce : bool = False
    # ★ 2026-10-03：非 record 呼叫只綁「可能 alpha >= 1/255」的 tile（rasterizer_impl.cu tileMayContribute）；渲染逐位元相同
    tile_cull : bool = False
    # ★ 2026-11-16 A-1（Fable）：每個 warp（16x2 像素條）先看顆粒的精確支撐盒（alpha >= 1/255 的範圍，R＝sqrt(2 ln(255 o)) 的圓錐盒 ∪ 低通圓盤，外擴 1 px）
    #   跟像素條有沒有交集，沒有就整個 warp 跳過那個配對。盒外本來就是 alpha < 1/255、走到 continue => 渲染逐位元相同、梯度只差加總順序。
    #   例外：訓練中累加 V/C 時跳過的配對覆蓋數照算、V 少掉 alpha < 1/255 的項；record pass（trim）不跳。
    skip_box : bool = False
    vc_cost_exact : bool = False   # ★ 2026-11-27 V/C 成本只算實際評估的配對（需 train_record；見 forward.cu g_skipf 32）
    vc_value_mask : bool = False   # ★ 2026-11-27 V/C 價值只算計分像素（pix_skip 改當價值遮罩，不略過渲染；g_skipf 64）
    # ★ 2026-11-16 A-3（Fable）：配對位元（bwd_pair_bit）從「整個 tile 有沒有人混合」改成「8 個 warp 各自有沒有人混合」，backward 每個 warp
    #   只走自己位元為 1 的配對；同時 backward 的近平面判準改成跟 forward 一樣（否則 forward 判掉的側對面元 backward 還會算梯度）。需 bwd_pair_bit。
    pair_bit_warp : bool = False
    # ★ 2026-11-21 純數學化簡 #1（紀錄/實驗分析/39）：射線-面元交點改用反單應 p' = (0,0,1/Z_c) + (x-x_mu) q0 + (y-y_mu) q1（每顆面元 9 個數），
    #   深度＝1/p'.z（本來就要的倒數），取代每配對的兩平面外積與兩次除法；backward 每配對只算 dL/dp'，每顆一次換回 dL/dT。
    #   只在 lean 訓練 forward（MODE 1）與 backward 的 opt 非 DST 路徑生效；數學上相同、浮點誤差與原寫法同級（不逐位元相同）。
    inv_homog : bool = False
    # ★ 2026-11-21 純數學化簡 #2：幾何配對遮罩——每個（tile, 面元）一次算出 8 個 warp（16x2 像素條）是否碰到精確支撐「橢圓∪低通圓盤」
    #   （每列一元二次、無除法、放寬 1%＋0.02 保守），warp 只查自己那一位。forward 的 lean／完整路徑（非 record）與 GEOM backward。
    #   離線量 skip_box 不跳的 warp 迭代再刪 41%；被跳的配對 alpha 必 < 1/255 => 渲染逐位元相同（V/C 同 skip_box：覆蓋數照算、V 少 < T/255 的項）。
    exact_strip_cull : bool = False
    aih_homog : bool = False   # ★ 2026-11-21 晚：反單應 backward 少歸約一格（紀錄/實驗分析/39 #9）

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)

        return visible

    def forward(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None,
                shs_rest = None, sh_adam = None, surf_tex = None, surf_thick = None, removal_acc = None):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([]).cuda()
        if colors_precomp is None:
            colors_precomp = torch.Tensor([]).cuda()

        if scales is None:
            scales = torch.Tensor([]).cuda()
        if rotations is None:
            rotations = torch.Tensor([]).cuda()
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([]).cuda()


        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
            shs_rest,
            sh_adam,
            surf_tex,
            surf_thick,
            removal_acc,
        )


class _ThickC(torch.autograd.Function):
    """★ 2026-11-29 固定厚度的 C＝(Cu, Cv, Cw, s_w)，逐顆在 CUDA 算（forward／backward 都是一個 kernel；第 4 欄 s_w 不回傳梯度）。"""
    @staticmethod
    def forward(ctx, means, scales, rots, campos, ratio_t, ratio_s: float):
        means, scales, rots = means.contiguous().float(), scales.contiguous().float(), rots.contiguous().float()
        rt = ratio_t.contiguous().float().reshape(-1) if ratio_t is not None else _empty_like_dev(means)
        C = _C.thick_c_forward(means, scales, rots, campos, rt, float(ratio_s))
        ctx.save_for_backward(means, scales, rots, campos, rt)
        ctx.ratio_s = float(ratio_s)
        return C

    @staticmethod
    def backward(ctx, gC):
        means, scales, rots, campos, rt = ctx.saved_tensors
        dm, ds, dq = _C.thick_c_backward(means, scales, rots, campos, rt, ctx.ratio_s, gC.contiguous().float())
        return dm, ds, dq, None, None, None


def surf_thick_C(means, scales, rots, campos, ratio):
    """ratio：純量（全部同比例）或逐顆張量 [N]／[N,1]（0＝這顆沒有厚度）。"""
    if torch.is_tensor(ratio):
        return _ThickC.apply(means, scales, rots, campos, ratio.detach(), 0.0)
    return _ThickC.apply(means, scales, rots, campos, None, float(ratio))


THICK_C_CUDA = True
# ★ 2026-11-28 呼叫端用它判斷這份光柵器支不支援面內亮度漸變（surf_tex）
SURF_TEX_SUPPORTED = True
# ★ 2026-11-29 固定厚度（surf_thick）
SURF_THICK_SUPPORTED = True
# ★ 2026-11-29 移除影響 R 的累加器（removal_acc）
REMOVAL_ACC_SUPPORTED = True
ALPHA_ONE_SUPPORTED = True
SAT_GRAD_SUPPORTED = True
BWD_WCUT_SUPPORTED = True   # ★ 2026-12-06
SH_WHITE_SUPPORTED = True   # ★ 11-29 白色秩 1：基底模式 shs_rest 可以是 [N, K, 1]
# ★ 2026-10-24 呼叫端（renderer）用它判斷這份光柵器支不支援 SH 分開存放／SH Adam 融進 backward（沒重編 => 屬性不存在 => 當場報錯）
SH_SPLIT_SUPPORTED = True
_EMPTY_DEV = {}
_EMPTY_HP = torch.empty(0, dtype=torch.float32)


def _empty_like_dev(t):
    e = _EMPTY_DEV.get(t.device)
    if e is None:
        e = _EMPTY_DEV[t.device] = torch.empty(0, dtype=torch.float32, device=t.device)
    return e


_EMPTY_U8 = {}


def _empty_u8_dev(t):
    e = _EMPTY_U8.get(t.device)
    if e is None:
        e = _EMPTY_U8[t.device] = torch.empty(0, dtype=torch.uint8, device=t.device)
    return e


# ★ 2026-11-05 呼叫端用它判斷這份光柵器支不支援 pix_skip／bwd_zero_skip（沒重編 => 屬性不存在 => 當場報錯）
PIX_SKIP_SUPPORTED = True
# ★ 2026-11-11 逐貢獻深度上限（depth_cap、第 9 個幾何通道）
DEPTH_CAP_SUPPORTED = True
# ★ 2026-11-11 逐顆累加落在上限後面的 T·α（depth_cap_acc）
DEPTH_CAP_ACCOUNT_SUPPORTED = True   # 規格 2 §1.3 的名稱


def _depth_cap_acc_of(raster_settings, means3D):
    """raster_settings.depth_cap_acc => (bh, tot)：兩個連續 float32 CUDA 張量、元素數＝顆數；沒設 => None。"""
    acc = getattr(raster_settings, "depth_cap_acc", None)
    if acc is None:
        return None
    bh, tot = acc
    P = means3D.shape[0]
    for t in (bh, tot):
        if t.numel() != P or t.dtype != torch.float32 or not t.is_cuda or not t.is_contiguous():
            raise ValueError(f"depth_cap_acc 必須是兩個元素數＝顆數 {P}、CUDA 上連續的 float32（收到 {tuple(t.shape)} {t.dtype}）")
    return bh, tot


def _depth_cap_of(raster_settings):
    """raster_settings.depth_cap => 給 C++ 的連續 float32 CUDA 張量（元素數要等於 H*W）；沒設、lean、record => None。"""
    cap = getattr(raster_settings, "depth_cap", None)
    if cap is None or getattr(raster_settings, "lean_render", False) or raster_settings.record_transmittance:
        return None
    if cap.numel() != raster_settings.image_height * raster_settings.image_width:
        raise ValueError(f"depth_cap 元素數 {cap.numel()} != H*W {raster_settings.image_height * raster_settings.image_width}")
    if cap.dtype != torch.float32 or not cap.is_cuda or not cap.is_contiguous():
        raise ValueError("depth_cap 必須是 CUDA 上連續的 float32")
    return cap


# ★ 2026-10-19 融合／稀疏 Adam（rasterize_points.cu FusedAdamCUDA；呼叫端＝internal/optimizers.py FusedAdam）
#   一個 kernel 一遍（讀 p/g/m/v、寫 p/m/v），算式與運算順序照 torch 2.0.1 foreach Adam；mask 非 None => 不可見的列整列不動。
#   FUSED_ADAM_VARIANT：0＝每個運算各自捨入、1＝a + b*c 收縮成 fma；預設用與 torch 逐位元一致的那個
#   （tools/check_lean_render.py adamcheck 量；結果寫在 internal/optimizers.py FusedAdam 的 docstring）。
FUSED_ADAM_VARIANT = 1
_EMPTY_MASK = {}


def fused_adam_(param, grad, exp_avg, exp_avg_sq, mask, beta1, beta2, eps, step_size, bc2_sqrt, variant=None):
    """就地更新 param／exp_avg／exp_avg_sq。step_size = -lr/bc1、bc2_sqrt = sqrt(1-beta2^t)（呼叫端以 double 算好，同 torch）。"""
    if mask is None:
        mask = _EMPTY_MASK.get(param.device)
        if mask is None:
            mask = _EMPTY_MASK[param.device] = torch.empty(0, dtype=torch.bool, device=param.device)
    _C.fused_adam(param, grad, exp_avg, exp_avg_sq, mask, beta1, 1 - beta1, beta2, 1 - beta2, eps, step_size, bc2_sqrt,
                  FUSED_ADAM_VARIANT if variant is None else int(variant))


def set_sh_basis(U):
    """★ 2026-11-21 晚 SH 可觀測子空間基底（紀錄/實驗分析/40）：U＝float32 [15, K]（K＝1..15）；None 或空張量＝關。
    開著時 shs_rest 要傳 [N, K, 3]（K 個基底係數），光柵器 forward 展開成 rest_l = Σ_j U[l, j] a_j、backward 梯度乘 U^T。
    是程式全域狀態（常數記憶體）：同一個 process 只能有一組基底。"""
    if U is None:
        U = torch.empty(0)
    _C.set_sh_basis(U.detach().float().cpu().contiguous())
