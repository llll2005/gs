/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

// ⚠ 2026-09-21 多回傳一個 `tiles`（逐顆 tile 數＝精確的 binning 成本）=> 10 個元素
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& colors,
	const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& transMat_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
	const float pp_shifty,
	const int image_height,
	const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool record_transmittance,
	const bool debug,
	const bool exact_conic_aabb,
	const int lean,
	const torch::Tensor& sh_rest,
	const torch::Tensor& pix_skip);   // ★ 2026-11-05 逐像素不計分遮罩（uint8 H*W；空張量＝不略過）

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
	 const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
	const torch::Tensor& colors,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& transMat_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
	const float pp_shifty,
	const torch::Tensor& dL_dout_color,
	const torch::Tensor& dL_dout_others,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool debug,
	const int geom_grad,
	const torch::Tensor& sh_rest,
	const torch::Tensor& adam_m_dc,
	const torch::Tensor& adam_v_dc,
	const torch::Tensor& adam_m_rest,
	const torch::Tensor& adam_v_rest,
	const torch::Tensor& adam_acc_rest,
	const torch::Tensor& adam_hp);

// ★ 2026-11-11 逐像素深度上限圖（rasterize_points.cu 末尾）
void SetDepthCap(const torch::Tensor& cap);
void SetShBasis(const torch::Tensor& U);   // ★ 2026-11-21 晚 SH 可觀測子空間基底
void SetDepthCapGradMode(int mode);   // ★ 2026-11-13 規格 3 §4-3

void SetDepthCapAcc(const torch::Tensor& bh, const torch::Tensor& tot);
void SetRemovalAcc(const torch::Tensor& racc);
torch::Tensor ThickCForward(const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& rots, const torch::Tensor& campos, const torch::Tensor& ratio, double ratio_s);   // ★ 2026-11-29
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ThickCBackward(const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& rots, const torch::Tensor& campos, const torch::Tensor& ratio, double ratio_s, const torch::Tensor& dC);   // ★ 2026-11-29 移除影響 R
void SetSurfThick(const torch::Tensor& thk, const torch::Tensor& dthk, const torch::Tensor& ext);   // ★ 2026-11-29 固定厚度
void SetSurfTex(const torch::Tensor& tex, const torch::Tensor& dtex);   // ★ 2026-11-28 面內亮度漸變

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix);

// ★ 2026-10-19 融合／稀疏 Adam（rasterize_points.cu 末尾）
void FusedAdamCUDA(
	torch::Tensor& param, const torch::Tensor& grad, torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
	const torch::Tensor& mask,
	const float b1, const float omb1, const float b2, const float omb2,
	const float eps, const float step_size, const float bc2s, const int variant);
