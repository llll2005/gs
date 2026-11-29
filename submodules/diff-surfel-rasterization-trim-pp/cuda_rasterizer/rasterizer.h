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

#ifndef CUDA_RASTERIZER_H_INCLUDED
#define CUDA_RASTERIZER_H_INCLUDED

#include <vector>
#include <functional>
#include <cstdint>

#include "sh_adam.h"

namespace CudaRasterizer
{
	class Rasterizer
	{
	public:

		// ★ 2026-11-11 逐像素深度上限圖（float H*W 的裝置端指標；nullptr／0＝清掉）。見 auxiliary.h CAP_OFFSET
		static void setDepthCap(const float* cap_inv, int n);
		static void setShBasis(const float* U, int K);
		static void setShWhite(bool w);   // ★ 11-29 白色秩 1   // ★ 2026-11-21 晚 SH 可觀測子空間基底（U 225 個 float、列距 15；K＝0 關）
		static void setDepthCapGradMode(int mode);   // ★ 2026-11-13 規格 3 §4-3
		// ★ 2026-11-11 逐顆累加落在上限後面的 T·α／有上限像素上的 T·α（float P 的裝置端指標；nullptr＝關）
		static void setDepthCapAcc(float* bh, float* tot);
		static void setRemovalAcc(float* racc);   // ★ 2026-11-29 移除影響 R（float x P；nullptr＝關）
		static void setSurfThick(const float* thk, float* dthk, float* ext);   // ★ 2026-11-29 固定厚度（thk float4 x P、dthk 同形狀、ext float2 x P；nullptr＝關）
		static void setSurfTex(const float* tex, float* dtex);   // ★ 2026-11-28 面內亮度漸變（tex float2 x P、dtex 同形狀；nullptr＝關）

		static void markVisible(
			int P,
			float* means3D,
			float* viewmatrix,
			float* projmatrix,
			bool* present);

		static int forward(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* transMat_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy, float pp_shifty,
			const bool prefiltered,
			float* out_color,
			float* out_others,
			float* transmittance,
			int* num_covered_pixels,
			bool record_transmittance,
			int* radii = nullptr,
			bool debug = false,
			// ★ 2026-09-21：逐顆的 tile 數（= binning 成本本身）。光柵器每步都算好，
			//   但過去只被 prefix sum 消費掉、從未暴露。Python 端的 `cost_budget` /
			//   `vpc` / `cost_aware_densify` 一直在用 `radii^2` 估它，而那個估計
			//   假設正方形、忽略 tile 量化、忽略螢幕裁切。nullptr = 不輸出（零成本）。
			int* out_tiles = nullptr,
			// ★ 2026-09-21 執行期旗標（見 auxiliary.h 的長註解）：編譯期版本讓 lab 的
			//   三槽平行 A/B **無法同時跑**，且誤用不會報錯。
			bool exact_conic_aabb = false,
			int lean = 0,
			const float* shs_rest = nullptr,   // ★ 2026-10-24 SH 分開存放（shs＝dc；M＝含 dc 的總係數數）
			const uint8_t* pix_skip = nullptr);   // ★ 2026-11-05 逐像素不計分遮罩（H*W，1＝略過；只在 lean 訓練 forward 用）

		static void backward(
			const int P, int D, int M, int R,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* transMat_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* campos,
			const float tan_fovx, float tan_fovy, float pp_shifty,
			const int* radii,
			char* geom_buffer,
			char* binning_buffer,
			char* image_buffer,
			const float* dL_dpix,
			const float* dL_depths,
			float* dL_dmean2D,
			float* dL_dnormal,
			float* dL_dopacity,
			float* dL_dcolor,
			float* dL_dmean3D,
			float* dL_dtransMat,
			float* dL_dsh,
			float* dL_dscale,
			float* dL_drot,
			bool debug,
			int geom_grad = 1,   // bit0 geom、bit1 關 absgrad
			// ★ 2026-10-24 SH 分開存放／SH 的 Adam 融進 backward（cuda_rasterizer/sh_adam.h）
			float* shs_rest = nullptr,
			float* dL_dsh_rest = nullptr,
			const ShAdamArgs* sh_adam = nullptr);
	};
};

#endif
