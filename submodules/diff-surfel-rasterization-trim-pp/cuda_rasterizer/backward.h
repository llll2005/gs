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

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include "sh_adam.h"

namespace BACKWARD
{
	// ★ 2026-11-07 alpha 上限（必須與 forward 相同；flags bit 128 => 0.999）
	void setAlphaMax(float a);
	void setSatGrad(bool on);   // ★ 11-29 截斷的配對不回傳 G／opacity 梯度
	void setBwdWMin(float w);   // ★ 12-06 反向截斷：lean 步配對權重 T·α < w 不回傳梯度（0＝關）
	void setSkipFlags(int f);   // ★ 2026-11-16 A-1／A-3：2＝A-1 backward、4＝A-3 backward（逐 warp 只走自己位元為 1 的配對）
	void setShBasis(const float* U, int K);
	void setShWhite(bool w);   // ★ 11-29 白色秩 1   // ★ 2026-11-21 晚 SH 可觀測子空間基底（forward.h 同名）
	// ★ 2026-11-11 逐像素深度上限圖（裝置端指標＋像素數；nullptr／0＝清掉）
	void setDepthCap(const float* cap_inv, int n);
	void setDepthCapGradMode(int mode);
	void setRemovalAcc(float* racc);   // ★ 2026-11-29 移除影響 R 的逐顆累加器（nullptr＝關）
	void setSurfThick(const float* thk, float* dthk, const float* ext);   // ★ 2026-11-29 固定厚度（nullptr＝關）
	void setSurfTex(const float* tex, float* dtex);   // ★ 2026-11-28 面內亮度漸變（nullptr＝關）   // ★ 2026-11-13 規格 3 §4-3（0＝現狀、3＝只補前面）

	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		float focal_x, float focal_y,
		const float* bg_color,
		const float2* means2D,
		const float4* normal_opacity,
		const float* transMats,
		const float* colors,
		const float* depths,
		const float* final_Ts,
		const uint32_t* n_contrib,
		const float* dL_dpixels,
		const float* dL_depths,
		float * dL_dtransMat,
		float3* dL_dmean2D,
		float* dL_dnormal3D,
		float* dL_dopacity,
		float* dL_dcolors,
		int flags = 1,    // bit0 geom、bit1 關 absgrad（見 backward.cu）
		const uint8_t* pair_used = nullptr,   // ★ 2026-10-16 配對貢獻 bit（只在 renderCUDA_opt 用）
		const float* aih = nullptr);   // ★ 2026-11-21 反單應交點（只在 renderCUDA_opt 非 DST；nullptr＝原寫法）

	void preprocess(
		int P, int D, int M,
		const float3* means,
		const int* radii,
		const float* shs,
		const bool* clamped,
		const glm::vec2* scales,
		const glm::vec4* rotations,
		const float scale_modifier,
		const float* transMats,
		const float* view,
		const float* proj,
		const float focal_x, const float focal_y,
		const float tan_fovx, const float tan_fovy, const float pp_shifty,
		const glm::vec3* campos,
		float3* dL_dmean2D,
		const float* dL_dnormal3D,
		float* dL_dtransMat,
		float* dL_dcolor,
		float* dL_dsh,
		glm::vec3* dL_dmeans,
		glm::vec2* dL_dscale,
		glm::vec4* dL_drot,
		// ★ 2026-10-24 SH 分開存放（shs_rest 非 nullptr）：shs／dL_dsh 是 dc、shs_rest／dL_dsh_rest 是其餘係數；
		//   sh_adam 非 nullptr => 不寫梯度，直接就地更新 shs／shs_rest 與它們的 Adam 動量（sh_adam.h）
		float* shs_rest = nullptr,
		float* dL_dsh_rest = nullptr,
		const ShAdamArgs* sh_adam = nullptr);
}

#endif
