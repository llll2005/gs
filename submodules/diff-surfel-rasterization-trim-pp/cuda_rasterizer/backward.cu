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

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

// ★ 2026-11-07 alpha 上限，必須與 forward 相同（見 forward.cu g_alpha_max）；旗標 bit 128（rasterizer_impl.cu 每次 backward 前設定）
__device__ float g_alpha_max_b = 0.99f;
// ★ 2026-11-29 面元核心飽和（使用者「面元飽和直接排兩塊」；renderer opacity_gain > 1，backward 旗標 bit14）：
//   α＝min(上限, o·G)，被上限截斷的配對 dα/dG＝dα/do＝0；原本 backward 一律照沒截斷算（straight-through），
//   o·κ 讓核心大片截斷時這個誤差會變大 => 開關打開時截斷的配對不回傳 G／opacity 的梯度（顏色、深度照舊）。關閉＝原行為。
__device__ bool g_sat_grad_b = false;
__device__ int g_skipf_b = 0;
// ★ 2026-12-06 反向微小貢獻截斷（使用者「改 CUDA 的反向截斷也作」；Gemini 提案 2）：只在 renderCUDA_opt（lean 步）。
//   配對權重 w = T·α < 門檻時，這個配對不算、不回傳任何梯度（顏色、幾何、不透明度、|g|），
//   但往前傳的狀態（T、accum_rec、last_color、last_alpha、DST 的 last_dL_dT）照常更新 => 前面顆粒的 dL/dα 仍然精確。
//   forward（渲染）完全不動。0＝關（程式路徑與舊版相同）。GEOM 路徑（幾何步）不看這個值。
__device__ float g_bwd_wmin_b = 0.f;
// ★ 2026-11-21 反單應交點：BACKWARD::render 真的走了 renderCUDA_opt（非 DST）且用了 aih 時記下指標，
//   BACKWARD::preprocess 開頭據此把 dL_dtransMat 的 9 格（Σ dx·g、Σ dy·g、Σ g）換算回 dL/dT，用完清掉。
static bool s_aih_hom = false;               // ★ 2026-11-21 晚 #9：這次 backward 沒有歸約 Σ g.z（換算時補回）
static const float* s_aih_conv = nullptr;   // ★ 2026-11-16 A-1／A-3（見 BACKWARD::setSkipFlags）
// ★ 2026-11-16 A-1／A-3：與 forward.cu computeAABB_R 逐字相同（兩個編譯單元各一份）
__device__ static bool computeAABB_R_b(const float *transMat, const float R, float2 & center, float2 & extent)
{
	glm::mat4x3 T = glm::mat4x3(
		transMat[0], transMat[1], transMat[2],
		transMat[3], transMat[4], transMat[5],
		transMat[6], transMat[7], transMat[8],
		transMat[6], transMat[7], transMat[8]
	);
	const float R2 = R * R;
	const glm::vec3 sgn = glm::vec3(R2, R2, -1.0f);
	float d = glm::dot(sgn, T[3] * T[3]);
	if (d == 0.0f) return false;
	glm::vec3 f = sgn * (1.0f / d);
	glm::vec3 p = glm::vec3(glm::dot(f, T[0] * T[3]), glm::dot(f, T[1] * T[3]), glm::dot(f, T[2] * T[3]));
	glm::vec3 h0 = p * p - glm::vec3(glm::dot(f, T[0] * T[0]), glm::dot(f, T[1] * T[1]), glm::dot(f, T[2] * T[2]));
	glm::vec3 h = sqrt(max(glm::vec3(0.0), h0));
	center = {p.x, p.y};
	extent = {h.x, h.y};
	return true;
}
// ★ 2026-11-11 逐像素深度上限圖（與 forward.cu 的 g_cap_inv／g_cap_n 同一份，呼叫端在 backward 前後設定與清掉）
__device__ const float* g_cap_inv_b = nullptr;
__device__ int g_cap_n_b = 0;
// ★ 2026-11-13 規格 3 §4-3（使用者 11-13「只補前面作」）：上限 B 的梯度模式。0＝現狀；3＝只補前面（capfc）：
//   B 的梯度只給在上限前面的貢獻（z·icap <= 1），而且只經由 α（前面變更不透明 => 後面分到的 T 變小 => B 變小）；
//   落在上限後面的貢獻收不到 B 的任何梯度（不經 α 變透明、也不經 z 往前推）。其他通道的梯度一律不動。
__device__ int g_cap_grad_mode_b = 0;
// ★ 2026-11-28 面內亮度漸變（forward.cu g_tex 的 backward 版）：g_tex_b＝每顆 g（float2）、g_dtex_b＝dL/dg（呼叫端歸零）。
//   像素顏色 c·f、f = max(0, 1 + g·s)：dL/dc 乘 f；dL/dg = Σ T·α (c·dL/dpix) s；交點位置多一項 dL/ds += T·α (c·dL/dpix) g（顏色斜率推面元）。
//   nullptr＝原寫法（逐位元相同）。
__device__ const float2* g_tex_b = nullptr;
__device__ float2* g_dtex_b = nullptr;
static bool s_tex_on_b = false;
// ★ 2026-11-29 固定厚度（forward.cu g_thk 的 backward 版；auxiliary.h thickRho／thickRhoGrad）：g_thk_b＝每顆 (Cu, Cv, Cw, s_w)、
//   g_dthk_b＝dL/d(Cu, Cv, Cw)（.w 不寫；呼叫端歸零）、g_thk_ext_b＝forward preprocess 寫的螢幕外擴。nullptr＝原寫法。
__device__ const float4* g_thk_b = nullptr;
__device__ float4* g_dthk_b = nullptr;
__device__ const float2* g_thk_ext_b = nullptr;
static bool s_thk_on_b = false;
// ★ 2026-11-29 第二輪自主研究 方向 1：移除影響 R_i = sum_p |delta_p|^2，delta_p = −alpha_i·dC_p/dalpha_i（alpha 合成對每顆 alpha 仿射 => 精確）。
//   dC/dalpha = T_i (c_i − c_back) − T_final/(1−alpha_i)·bg（與 dL_dalpha 同一組量）；只在 lean 的 renderCUDA_opt 累加（同 V/C 只在 lean forward 累加）。
//   g_racc_b＝每顆累加器（呼叫端歸零、跨步累加）；nullptr＝關（逐位元不變）。
__device__ float* g_racc_b = nullptr;
static bool s_rac_on_b = false;
namespace cg = cooperative_groups;

// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs)
{
	// Compute intermediate values, as it is done during forward
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	// Target location for this Gaussian to write SH gradients to
	glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;

	// No tricks here, just high school-level calculus.
	float dRGBdsh0 = SH_C0;
	dL_dsh[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		dL_dsh[1] = dRGBdsh1 * dL_dRGB;
		dL_dsh[2] = dRGBdsh2 * dL_dRGB;
		dL_dsh[3] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh[3];
		dRGBdy = -SH_C1 * sh[1];
		dRGBdz = SH_C1 * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			dL_dsh[4] = dRGBdsh4 * dL_dRGB;
			dL_dsh[5] = dRGBdsh5 * dL_dRGB;
			dL_dsh[6] = dRGBdsh6 * dL_dRGB;
			dL_dsh[7] = dRGBdsh7 * dL_dRGB;
			dL_dsh[8] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				dL_dsh[9] = dRGBdsh9 * dL_dRGB;
				dL_dsh[10] = dRGBdsh10 * dL_dRGB;
				dL_dsh[11] = dRGBdsh11 * dL_dRGB;
				dL_dsh[12] = dRGBdsh12 * dL_dRGB;
				dL_dsh[13] = dRGBdsh13 * dL_dRGB;
				dL_dsh[14] = dRGBdsh14 * dL_dRGB;
				dL_dsh[15] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
					SH_C3[1] * sh[10] * yz +
					SH_C3[2] * sh[11] * -2.f * xy +
					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh[14] * 2.f * xz +
					SH_C3[6] * sh[15] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
					SH_C3[1] * sh[10] * xz +
					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
					SH_C3[4] * sh[13] * -2.f * xy +
					SH_C3[5] * sh[14] * -2.f * yz +
					SH_C3[6] * sh[15] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh[10] * xy +
					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
					SH_C3[5] * sh[14] * (xx - yy));
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// ★ 2026-10-24 SH 的 Adam 更新（單一元素）：與 rasterize_points.cu fusedAdamCUDA<VAR=1> 逐條相同的 intrinsics。
__device__ __forceinline__ void shAdam1(float& p, const float g, float& m, float& v,
	const float b1, const float omb1, const float b2, const float omb2, const float eps, const float ss, const float bc2s)
{
	float mi = __fmul_rn(m, b1);
	float vi = __fmul_rn(v, b2);
	mi = __fmaf_rn(omb1, g, mi);
	vi = __fmaf_rn(omb2, __fmul_rn(g, g), vi);
	const float d = __fadd_rn(__fdiv_rn(__fsqrt_rn(vi), bc2s), eps);
	const float q = __fdiv_rn(mi, d);
	p = __fmaf_rn(ss, q, p);
	m = mi;
	v = vi;
}

// ★ 2026-10-24 SH 分開存放的 backward：梯度算式與 computeColorFromSH（backward）逐字相同；只換係數來源，
//   每個係數的梯度輸出到 g[0..15]（呼叫端決定寫到哪：分開的梯度陣列，或 shared memory 再合併做 Adam）。
//   對位置的回傳（view-dependent color）照原版累加進 dL_dmeans。未算到的高階係數（deg < 3）g 維持 0。
// ★ 11-21 晚：內層直接吃「這顆的 15 個高階係數」rr（基底模式傳展開後的區域陣列）；外層 computeColorFromSHSplitBwd 照舊從 shs_rest 取。
__device__ __forceinline__ void computeColorFromSHSplitBwdRR(int idx, int deg, const glm::vec3* means, glm::vec3 campos,
	const float* shs_dc, const glm::vec3* rr, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans,
	glm::vec3* g)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

#define SHK(k) rr[(k) - 1]
	for (int k = 0; k < 16; k++) g[k] = glm::vec3(0.f);

	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	float dRGBdsh0 = SH_C0;
	g[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		g[1] = dRGBdsh1 * dL_dRGB;
		g[2] = dRGBdsh2 * dL_dRGB;
		g[3] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * SHK(3);
		dRGBdy = -SH_C1 * SHK(1);
		dRGBdz = SH_C1 * SHK(2);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			g[4] = dRGBdsh4 * dL_dRGB;
			g[5] = dRGBdsh5 * dL_dRGB;
			g[6] = dRGBdsh6 * dL_dRGB;
			g[7] = dRGBdsh7 * dL_dRGB;
			g[8] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * SHK(4) + SH_C2[2] * 2.f * -x * SHK(6) + SH_C2[3] * z * SHK(7) + SH_C2[4] * 2.f * x * SHK(8);
			dRGBdy += SH_C2[0] * x * SHK(4) + SH_C2[1] * z * SHK(5) + SH_C2[2] * 2.f * -y * SHK(6) + SH_C2[4] * 2.f * -y * SHK(8);
			dRGBdz += SH_C2[1] * y * SHK(5) + SH_C2[2] * 2.f * 2.f * z * SHK(6) + SH_C2[3] * x * SHK(7);

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				g[9] = dRGBdsh9 * dL_dRGB;
				g[10] = dRGBdsh10 * dL_dRGB;
				g[11] = dRGBdsh11 * dL_dRGB;
				g[12] = dRGBdsh12 * dL_dRGB;
				g[13] = dRGBdsh13 * dL_dRGB;
				g[14] = dRGBdsh14 * dL_dRGB;
				g[15] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * SHK(9) * 3.f * 2.f * xy +
					SH_C3[1] * SHK(10) * yz +
					SH_C3[2] * SHK(11) * -2.f * xy +
					SH_C3[3] * SHK(12) * -3.f * 2.f * xz +
					SH_C3[4] * SHK(13) * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * SHK(14) * 2.f * xz +
					SH_C3[6] * SHK(15) * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * SHK(9) * 3.f * (xx - yy) +
					SH_C3[1] * SHK(10) * xz +
					SH_C3[2] * SHK(11) * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * SHK(12) * -3.f * 2.f * yz +
					SH_C3[4] * SHK(13) * -2.f * xy +
					SH_C3[5] * SHK(14) * -2.f * yz +
					SH_C3[6] * SHK(15) * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * SHK(10) * xy +
					SH_C3[2] * SHK(11) * 4.f * 2.f * yz +
					SH_C3[3] * SHK(12) * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * SHK(13) * 4.f * 2.f * xz +
					SH_C3[5] * SHK(14) * (xx - yy));
			}
		}
	}
#undef SHK

	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

__device__ void computeColorFromSHSplitBwd(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos,
	const float* shs_dc, const float* shs_rest, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans,
	glm::vec3* g)
{
	const glm::vec3* rr = ((const glm::vec3*)shs_rest) + idx * (max_coeffs - 1);
	computeColorFromSHSplitBwdRR(idx, deg, means, campos, shs_dc, rr, clamped, dL_dcolor, dL_dmeans, g);
}

// ★ 2026-11-21 晚 SH 可觀測子空間基底（紀錄/實驗分析/40；forward.cu 同名說明）：a（K 個／色版）-> rr = U a；梯度 dL/da = U^T dL/drr。
__constant__ float c_shU_b[225];
__constant__ int c_shK_b;
static int s_shK_b = 0;
__constant__ int c_shW_b;   // ★ 11-29 白色秩 1（見 forward.cu c_shW_f）
void BACKWARD::setShWhite(bool w) { const int v = w ? 1 : 0; static int cur = -1; if (v != cur) { cudaMemcpyToSymbol(c_shW_b, &v, sizeof(int)); cur = v; } }
void BACKWARD::setShBasis(const float* U, int K)
{
	if (K > 0) cudaMemcpyToSymbol(c_shU_b, U, sizeof(float) * 225);
	cudaMemcpyToSymbol(c_shK_b, &K, sizeof(int));
	s_shK_b = K;
}
__device__ __forceinline__ void shBasisExpand(const float* shs_rest, int idx, glm::vec3* rr)
{
	const int K = c_shK_b;
	glm::vec3 av[15];
	if (c_shW_b) {   // ★ 11-29 白色秩 1
		const float* aw = shs_rest + idx * K;
		for (int j = 0; j < K; j++) av[j] = glm::vec3(aw[j]);
	} else {
		const glm::vec3* aa = ((const glm::vec3*)shs_rest) + idx * K;
		for (int j = 0; j < K; j++) av[j] = aa[j];
	}
	for (int l = 0; l < 15; l++) {
		glm::vec3 acc(0.f);
		for (int j = 0; j < K; j++) acc += c_shU_b[l * 15 + j] * av[j];
		rr[l] = acc;
	}
}
// g[1..15]（對 rr 的梯度）-> ga[0..K-1]（對 a 的梯度）
__device__ __forceinline__ void shBasisReduce(const glm::vec3* g, glm::vec3* ga)
{
	const int K = c_shK_b;
	for (int j = 0; j < K; j++) {
		glm::vec3 acc(0.f);
		for (int l = 0; l < 15; l++) acc += c_shU_b[l * 15 + j] * g[l + 1];
		ga[j] = acc;
	}
}


// Backward version of the rendering procedure.
// ★ 2026-10-02 GEOM（lean_render）：GEOM=true 就是原本的 kernel，原始碼一字不動。
//   GEOM=false 給「幾何輸出（深度／alpha／法線／中位深度／distortion）沒有進 loss」的情況：
//   那時 dL_depths 全為 0，原 kernel 仍逐（像素, 顆粒）做 3 個加 0 的法線 atomicAdd、
//   深度／distortion／中位深度的梯度算術，以及次像素分支的一個加 0 的 transMat atomicAdd。
//   它們對任何梯度的貢獻都恰為 0（x + 0 = x）=> 跳過後梯度數值相同。
// ★ 2026-10-09 ABS：執行期開關（absgrad_gate）。ABS=false 時不做 absgrad 那一次 atomicAdd（dL_dmean2D.z 維持 0）；
//   其他梯度與 ABS=true 完全相同（.z 從來沒被讀）。編譯期 ABSGRAD=0 仍可整個拿掉。
template <uint32_t C, bool GEOM, bool ABS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ normal_opacity,
	const float* __restrict__ transMats,
	const float* __restrict__ colors,
	const float* __restrict__ depths,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	const float* __restrict__ dL_depths,
	float * __restrict__ dL_dtransMat,
	float3* __restrict__ dL_dmean2D,
	float* __restrict__ dL_dnormal3D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const float* __restrict__ aih)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x + 0.5, (float)pix.y + 0.5};

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_normal_opacity[BLOCK_SIZE];
	// ★ 2026-11-16 A-1／A-3：A-1 也用在完整路徑步
	const bool a1g = (g_skipf_b & 2) != 0;
	__shared__ float4 collected_boxg[BLOCK_SIZE];
	const bool xcg = (aih != nullptr) && (g_skipf_b & 16);   // ★ 11-21 幾何配對遮罩（forward.cu 同名說明；完整路徑步沒有配對位元可用）
	__shared__ unsigned char s_xmg[BLOCK_SIZE];
	const int widg = block.thread_rank() >> 5;
	const float gx0 = (float)pix_min.x + 0.5f, gx1 = (float)pix_min.x + 15.5f;
	const float gy0 = (float)pix_min.y + 2.f * widg + 0.5f, gy1 = gy0 + 1.f;
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];
	// __shared__ float collected_depths[BLOCK_SIZE];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];

#if RENDER_AXUTILITY
	float dL_dreg;
	float dL_ddepth;
	float dL_daccum;
	float dL_dnormal2D[3];
	const int median_contributor = (GEOM && inside) ? n_contrib[pix_id + H * W] : 0;
	float dL_dmedian_depth;
	float dL_dmax_dweight;

	if (GEOM && inside) {
		dL_ddepth = dL_depths[DEPTH_OFFSET * H * W + pix_id];
		dL_daccum = dL_depths[ALPHA_OFFSET * H * W + pix_id];
		dL_dreg = dL_depths[DISTORTION_OFFSET * H * W + pix_id];
		for (int i = 0; i < 3; i++) 
			dL_dnormal2D[i] = dL_depths[(NORMAL_OFFSET + i) * H * W + pix_id];

		dL_dmedian_depth = dL_depths[MIDDEPTH_OFFSET * H * W + pix_id];
		dL_dmax_dweight = dL_depths[MEDIAN_WEIGHT_OFFSET * H * W + pix_id];
	}

	// for compute gradient with respect to depth and normal
	float last_depth = 0;
	float last_normal[3] = { 0 };
	float accum_depth_rec = 0;
	float accum_alpha_rec = 0;
	float accum_normal_rec[3] = {0};
	// for compute gradient with respect to the distortion map
	const float final_D = (GEOM && inside) ? final_Ts[pix_id + H * W] : 0;
	const float final_D2 = (GEOM && inside) ? final_Ts[pix_id + 2 * H * W] : 0;
	const float final_A = 1 - T_final;
	float last_dL_dT = 0;
	// ★ 2026-11-11 逐貢獻深度上限（CAP_OFFSET）：B = Σ T·α·max(z·icap − 1, 0)，與期望深度通道同一套回傳方式
	float icap = 0.f, dL_dcap = 0.f, last_cap = 0.f, accum_cap_rec = 0.f;
	if (GEOM && inside && g_cap_n_b == W * H) {
		icap = g_cap_inv_b[pix_id];
		dL_dcap = dL_depths[CAP_OFFSET * H * W + pix_id];
	}
	const bool cap_front_only = (g_cap_grad_mode_b == 3);   // ★ 11-13 只補前面
#endif

	if (inside){
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };

	// Gradient of pixel coordinate w.r.t. normalized 
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_normal_opacity[block.thread_rank()] = normal_opacity[coll_id];
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
			if (a1g) {
				const float op = normal_opacity[coll_id].w;
				float4 bx = make_float4(-1e30f, 1e30f, -1e30f, 1e30f);
				if (op > 1.0f / 255.0f) {
					const float RE = sqrtf(fmaxf(2.f * logf(255.f * op), 1e-12f));
					float2 cc, ce;
					if (computeAABB_R_b(transMats + 9 * coll_id, RE, cc, ce)) {
						const float2 xy0 = points_xy_image[coll_id]; const float fs = FILTER_SIZE_C * RE;
						bx = make_float4(fminf(cc.x - ce.x, xy0.x - fs) - 1.f, fmaxf(cc.x + ce.x, xy0.x + fs) + 1.f,
						                 fminf(cc.y - ce.y, xy0.y - fs) - 1.f, fmaxf(cc.y + ce.y, xy0.y + fs) + 1.f);
					}
				}
				if (g_thk_b != nullptr) { const float2 e = g_thk_ext_b[coll_id]; bx.x -= e.x; bx.y += e.x; bx.z -= e.y; bx.w += e.y; }   // ★ 11-29 固定厚度
				collected_boxg[block.thread_rank()] = bx;
			}
			if (xcg)
				s_xmg[block.thread_rank()] = (g_thk_b != nullptr && (g_thk_ext_b[coll_id].x > 0.f || g_thk_ext_b[coll_id].y > 0.f)) ? (unsigned char)0xFFu   // ★ 11-29 固定厚度：只有厚度投影 >= 0.5 px 的才不用遮罩
					: (unsigned char)aihTileMask(aih + 9 * coll_id, aihTauLoose(normal_opacity[coll_id].w), points_xy_image[coll_id], pix_min);
				// collected_depths[block.thread_rank()] = depths[coll_id];
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;
			if (xcg && !((s_xmg[j] >> widg) & 1u)) continue;   // ★ 11-21
			if (a1g) { const float4 b = collected_boxg[j]; if (b.y < gx0 || b.x > gx1 || b.w < gy0 || b.z > gy1) continue; }

			// compute ray-splat intersection as before
			float3 Tu = collected_Tu[j];
			float3 Tv = collected_Tv[j];
			float3 Tw = collected_Tw[j];
			// compute two planes intersection as the ray intersection
			float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
			float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
			// cross product of two planes is a line (i.e., homogeneous point), See Eq. (10)
			float3 p = crossProduct(k, l);
#if BACKFACE_CULL
			// May hanle this by replacing a low pass filter,
			// but this case is extremely rare.
			if (p.z == PZ_ZERO) continue; // there is not intersection
#endif

			float2 s = {p.x / p.z, p.y / p.z}; 
			// Compute Mahalanobis distance in the canonical splat' space
			float rho3d = (s.x * s.x + s.y * s.y); // splat distance
			float4 thk = make_float4(0.f, 0.f, 0.f, 0.f);   // ★ 11-29 固定厚度
			if (g_thk_b != nullptr) { thk = g_thk_b[collected_id[j]]; rho3d = thickRho(s, rho3d, thk); }
			
			// Add low pass filter according to Botsch et al. [2005],
			// see Eq. (11) from 2DGS paper. 
			float2 xy = collected_xy[j];
			// 2d screen distance
			float2 d = {xy.x - pixf.x, xy.y - pixf.y};
			float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y); // screen distance
			float rho = min(rho3d, rho2d);
			
			// Compute accurate depth when necessary
			float c_d = (rho3d <= rho2d) ? (s.x * Tw.x + s.y * Tw.y) + Tw.z : Tw.z;
			if (c_d < NEAR_C) continue;

			float4 nor_o = collected_normal_opacity[j];
			float normal[3] = {nor_o.x, nor_o.y, nor_o.z};

			float power = -0.5f * rho;
			if (power > 0.0f)
				continue;

			const float G = exp(power);
			const float alpha = min(g_alpha_max_b, nor_o.w * G);
			if (alpha < 1.0f / 255.0f)
				continue;

			T = T / (1.f - alpha);
			const float dchannel_dcolor = alpha * T;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dalpha = 0.0f;
			const int global_id = collected_id[j];
			// ★ 11-28 面內亮度漸變
			float tf = 1.f, dL_dtf = 0.f; float2 tg = {0.f, 0.f}; bool tex_grad = false;
			if (g_tex_b != nullptr && rho3d <= rho2d) {
				tg = g_tex_b[global_id];
				const float u = 1.f + tg.x * s.x + tg.y * s.y;
				tf = fmaxf(0.f, u); tex_grad = (u > 0.f);
			}
			if (g_tex_b == nullptr) {
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}
			} else {
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				const float cp = c * tf;
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = cp;
				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (cp - accum_rec[ch]) * dL_dchannel;
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * tf * dL_dchannel);
				dL_dtf += c * dL_dchannel;
			}
			dL_dtf *= dchannel_dcolor;
			}

			float dL_dz = 0.0f;
			float dL_dweight = 0;
			float cap_v = 0.f;
#if RENDER_AXUTILITY
			if (GEOM) {
			float m_d = NDC_MAP(c_d);
			float dmd_dd = NDC_DMD(c_d);
			if (contributor == median_contributor-1) {
				dL_dz += dL_dmedian_depth;
				dL_dweight += dL_dmax_dweight;
			}
#if DETACH_WEIGHT 
			// if not detached weight, sometimes 
			// it will bia toward creating extragated 2D Gaussians near front
			dL_dweight += 0;
#else
			dL_dweight += (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;
#endif
			dL_dalpha += dL_dweight - last_dL_dT;
			// propagate the current weight W_{i} to next weight W_{i-1}
			last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
			float dL_dmd = 2.0f * (T * alpha) * (m_d * final_A - final_D) * dL_dreg;
			dL_dz += dL_dmd * dmd_dd;

			// Propagate gradients w.r.t ray-splat depths
			accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
			last_depth = c_d;
			dL_dalpha += (c_d - accum_depth_rec) * dL_ddepth;
			// ★ 11-11 逐貢獻深度上限：v_i = max(z_i·icap − 1, 0)（icap＝0 的像素恆為 0）
			if (icap > 0.f) cap_v = fmaxf(c_d * icap - 1.f, 0.f);
			accum_cap_rec = last_alpha * last_cap + (1.f - last_alpha) * accum_cap_rec;
			last_cap = cap_v;
			if (!(cap_front_only && cap_v > 0.f))                  // ★ 11-13 只補前面：後面的貢獻不拿 B 的 α 梯度（前面的照舊：−accum·dL_dcap）
				dL_dalpha += (cap_v - accum_cap_rec) * dL_dcap;
			// Propagate gradients w.r.t. color ray-splat alphas
			accum_alpha_rec = last_alpha * 1.0 + (1.f - last_alpha) * accum_alpha_rec;
			dL_dalpha += (1 - accum_alpha_rec) * dL_daccum;

			// Propagate gradients to per-Gaussian normals
			for (int ch = 0; ch < 3; ch++) {
				accum_normal_rec[ch] = last_alpha * last_normal[ch] + (1.f - last_alpha) * accum_normal_rec[ch];
				last_normal[ch] = normal[ch];
				dL_dalpha += (normal[ch] - accum_normal_rec[ch]) * dL_dnormal2D[ch];
				atomicAdd((&dL_dnormal3D[global_id * 3 + ch]), alpha * T * dL_dnormal2D[ch]);
			}
			}
#endif

			dL_dalpha *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;

			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			float bg_dot_dpixel = 0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;


			// Helpful reusable temporary variables
			const float satg = (g_sat_grad_b && nor_o.w * G > g_alpha_max_b) ? 0.f : 1.f;   // ★ 11-29 截斷的配對不回傳 G／opacity 梯度
			const float dL_dG = nor_o.w * dL_dalpha * satg;
#if RENDER_AXUTILITY
			if (GEOM) dL_dz += alpha * T * dL_ddepth; 
			if (GEOM && cap_v > 0.f && !cap_front_only) dL_dz += alpha * T * dL_dcap * icap;   // ★ 11-11 dB/dz_i = T·α·icap（超出上限時）
#endif

			if (rho3d <= rho2d) {
				// Update gradients w.r.t. covariance of Gaussian 3x3 (T)
				float2 dL_ds = {
					dL_dG * -G * s.x + dL_dz * Tw.x,
					dL_dG * -G * s.y + dL_dz * Tw.y
				};
				if (thk.w > 0.f) {   // ★ 11-29 固定厚度：rho' 對交點 s 與 C 的導數（取代 |s|^2 的 2s）
					float2 drs; float3 drc; thickRhoGrad(s, rho3d, thk, drs, drc);
					const float dL_drho = -0.5f * dL_dG * G;
					dL_ds = { dL_drho * drs.x + dL_dz * Tw.x, dL_drho * drs.y + dL_dz * Tw.y };
					atomicAdd(&g_dthk_b[global_id].x, dL_drho * drc.x);
					atomicAdd(&g_dthk_b[global_id].y, dL_drho * drc.y);
					atomicAdd(&g_dthk_b[global_id].z, dL_drho * drc.z);
				}
				// [ABSGRAD 2026-08-25] AbsGS (arXiv 2404.10484 §3.2) 的 2DGS 對應物。
				// 原文證明：3DGS 的 screen-space 位置梯度 sum_p dL/dmu 會因為 splat 中心兩側
				// 的像素推向相反方向而互相抵消（梯度碰撞），所以過度重建的大高斯永遠達不到
				// 分裂門檻；修法是**先取絕對值再求和**。
				// 2DGS 走 ray-splat 路徑（rho3d <= rho2d，即解析良好的粒子）時，位置訊號是
				// `dL_ds`＝「loss 想把 ray-splat 交點移到 splat 上的別處」，與 AbsGS 微分的
				// 是同一個物件，只是用 splat 局部座標表示；它同樣會抵消。而它立刻被轉成
				// dL_dTu/Tv/Tw 埋進 9 個 transMat 分量、與旋轉/尺度梯度混在一起
				// => 逐顆的位置訊號目前無處可取。
				// `dL_dmean2D.z` 全檔從未被讀（梯度鏈只用 .x/.y，見本檔 629-632）
				// => 借它當累加器，不影響任何梯度、不需新 buffer、不改 API。
				// ⚠ 刻意**只**在此分支累加：else 分支是次像素 fallback，其梯度是螢幕座標，
				//   單位不同，混在同一個累加器會讓排序失去意義。次像素粒子讀到 0 是對的
				//   （本來就不該往那裡增生）。
#if ABSGRAD
				if (ABS) atomicAdd(&dL_dmean2D[global_id].z, fabsf(dL_ds.x) + fabsf(dL_ds.y));
#endif
				if (tex_grad) {   // ★ 11-28 面內亮度漸變：顏色斜率推交點（|g| 累加器照舊不含這項）
					dL_ds.x += dL_dtf * tg.x; dL_ds.y += dL_dtf * tg.y;
					atomicAdd(&g_dtex_b[global_id].x, dL_dtf * s.x);
					atomicAdd(&g_dtex_b[global_id].y, dL_dtf * s.y);
				}
				float3 dz_dTw = {s.x, s.y, 1.0};
				float dsx_pz = dL_ds.x / p.z;
				float dsy_pz = dL_ds.y / p.z;
				float3 dL_dp = {dsx_pz, dsy_pz, -(dsx_pz * s.x + dsy_pz * s.y)};
				float3 dL_dk = crossProduct(l, dL_dp);
				float3 dL_dl = crossProduct(dL_dp, k);

				float3 dL_dTu = {-dL_dk.x, -dL_dk.y, -dL_dk.z};
				float3 dL_dTv = {-dL_dl.x, -dL_dl.y, -dL_dl.z};
				float3 dL_dTw = {
					pixf.x * dL_dk.x + pixf.y * dL_dl.x + dL_dz * dz_dTw.x, 
					pixf.x * dL_dk.y + pixf.y * dL_dl.y + dL_dz * dz_dTw.y, 
					pixf.x * dL_dk.z + pixf.y * dL_dl.z + dL_dz * dz_dTw.z};


				// Update gradients w.r.t. 3D covariance (3x3 matrix)
				atomicAdd(&dL_dtransMat[global_id * 9 + 0],  dL_dTu.x);
				atomicAdd(&dL_dtransMat[global_id * 9 + 1],  dL_dTu.y);
				atomicAdd(&dL_dtransMat[global_id * 9 + 2],  dL_dTu.z);
				atomicAdd(&dL_dtransMat[global_id * 9 + 3],  dL_dTv.x);
				atomicAdd(&dL_dtransMat[global_id * 9 + 4],  dL_dTv.y);
				atomicAdd(&dL_dtransMat[global_id * 9 + 5],  dL_dTv.z);
				atomicAdd(&dL_dtransMat[global_id * 9 + 6],  dL_dTw.x);
				atomicAdd(&dL_dtransMat[global_id * 9 + 7],  dL_dTw.y);
				atomicAdd(&dL_dtransMat[global_id * 9 + 8],  dL_dTw.z);
			} else {
				// // Update gradients w.r.t. center of Gaussian 2D mean position
				float dG_ddelx = -G * FILTER_INV_SQ_C * d.x;
				float dG_ddely = -G * FILTER_INV_SQ_C * d.y;
				atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx); // not scaled
				atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely); // not scaled
				if (GEOM) atomicAdd(&dL_dtransMat[global_id * 9 + 8],  dL_dz); // propagate depth loss
			}

			// Update gradients w.r.t. opacity of the Gaussian
			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha * satg);
		}
	}
}

// ★★ 2026-10-09 lean 路徑（GEOM=false）專用的最佳化 backward（原 renderCUDA 一字不動 => 預設路徑零擾動）。
//   SAT：飽和跳過 —— 先取 tile 內 256 個像素「最後貢獻者」的最大值 M，只載入清單前 M 個（M 之後對所有像素都是被擋住的，
//        原 kernel 也會逐一跳過它們，只是仍然整批載入）。處理的配對與順序完全相同。
//   RED：block 內先加總 —— 每個 (像素,顆粒) 的梯度先在 warp 內 cg::reduce、再 atomicAdd 到 shared memory，
//        每批結束時每顆只做一次全域 atomic（同 forward.cu recordReduceCUDA 的模式）。只差浮點加總順序。
//   梯度量（逐顆 16 個）：顏色 3、transMat 9（ray-splat 分支）、mean2D.xy 2（次像素 fallback）、absgrad 1、opacity 1。
//   ★ 2026-10-19 DST（dist 版 lean，使用者 10-19）：另加深度失真（distortion）的梯度，算式與 renderCUDA<GEOM=true> 逐字相同
//        （dL_dweight／last_dL_dT 回傳到 alpha、dL_dmd -> dL_dz 經交點深度到 transMat；次像素分支加到 transMat[8]）；
//        法線／深度／alpha 累積／中位深度的梯度照樣不算（呼叫端保證那些通道沒進 loss）。DST=false 時程式路徑與舊版相同。
#define OPT_NG 16
template <uint32_t C, bool ABS, bool SAT, bool RED, bool DST, bool TEX = false, bool THK = false, bool RAC = false>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA_opt(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ normal_opacity,
	const float* __restrict__ transMats,
	const float* __restrict__ colors,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float * __restrict__ dL_dtransMat,
	float3* __restrict__ dL_dmean2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const uint8_t* __restrict__ pair_used,
	const float* __restrict__ dL_depths,
	const bool zskip,
	const float* __restrict__ aih)
{
	// ★ 2026-11-21 aih（反單應交點；只在 DST=false 且非 nullptr）：Tu/Tv/Tw 槽位改放 q0、q1、(x_mu, y_mu, 1/Z_c)，
	//   逐配對只算 dL/dp'（p' = (0,0,1/Z_c) + dx q0 + dy q1），存進 dL_dtransMat 的 9 格＝Σ dx·g、Σ dy·g、Σ g；
	//   每顆面元在 BACKWARD::preprocess 開頭換算回 dL/dT（aihToTransGradCUDA，dL/dM = -Q^T G Q^T）。nullptr＝原寫法一字不動。
	// ★ 2026-11-05 ZSKIP（zskip=true）：上游梯度全為 0 的像素（顏色 3 通道、DST 時再加 distortion）整個不處理——
	//   它對每個配對的 16 個梯度量都恰為 0（dL_dalpha 的每一項都乘到 dL_dpixel 或 dL_dreg），原本只是算完再丟。
	//   做法＝把它的最後貢獻者當成 0：valid 恆為 false、也不參與 SAT 的 tile 內最大值 => 整塊都是零梯度的 tile 直接結束。
	//   主要對象：塊外遮罩的 C 區（metric 把 C 像素的 render 換成 detach => 梯度恰為 0）。
	//   梯度只差浮點加總順序（warp 內有效 lane 變少時 __popc(m) >= 3 的分支可能改走逐 lane atomic），與 RED 同級。
	// ★ 2026-10-16 PB（pair_used != nullptr）：配對貢獻 bit。forward 記下「這個 (tile,顆粒) 配對有沒有被任一像素混合」；
	//   沒被混合的配對對每個像素都是 valid=false（條件逐條相同：contributor<last、NEAR_PLANE、power、alpha>=1/255）=> 梯度恆 0。
	//   每批載入時用 warp ballot＋前綴和把 bit=1 的依原順序擠到 shared 前段，只迭代這些 => 處理的有效配對與順序完全相同。
	static_assert(!(TEX && THK), "面內亮度漸變與固定厚度不能同時開");
	static_assert(!(TEX && RAC), "面內亮度漸變與移除影響累加不能同時開");
	constexpr int NG = (TEX ? OPT_NG + 2 : (THK ? OPT_NG + 3 : OPT_NG)) + (RAC ? 1 : 0);   // ★ 11-29 RAC：最後一格＝alpha^2·|dC/dalpha|^2   // ★ 11-28 面內亮度漸變：g[16]、g[17]＝dL/dg；★ 11-29 固定厚度：g[16..18]＝dL/dC
	auto block = cg::this_thread_block();
	auto warp = cg::tiled_partition<32>(block);
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x + 0.5, (float)pix.y + 0.5};
	const bool inside = pix.x < W && pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	bool zg = false;
	if (zskip && inside) {
		zg = true;
		for (int i = 0; i < C; i++) zg = zg && (dL_dpixels[i * H * W + pix_id] == 0.f);
		if (DST) zg = zg && (dL_depths[DISTORTION_OFFSET * H * W + pix_id] == 0.f);
	}
	const int last_contributor = (inside && !zg) ? n_contrib[pix_id] : 0;

	int span = range.y - range.x;
	__shared__ int s_max;
	if (SAT) {
		if (block.thread_rank() == 0) s_max = 0;
		block.sync();
		const int wm = cg::reduce(warp, last_contributor, cg::greater<int>());
		if (warp.thread_rank() == 0) atomicMax(&s_max, wm);
		block.sync();
		span = min(span, s_max);
	}
	const int rounds = (span + BLOCK_SIZE - 1) / BLOCK_SIZE;
	int toDo = span;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_normal_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];
	__shared__ float s_g[RED ? NG : 1][RED ? BLOCK_SIZE : 1];
	__shared__ int s_cnt[RED ? BLOCK_SIZE : 1];
	__shared__ int collected_q[BLOCK_SIZE];        // 擠壓後每個槽位的原始序號（＝原本的 contributor）
	__shared__ int s_wcnt[BLOCK_SIZE / 32];
	const bool pb = (pair_used != nullptr);
	// ★ 2026-11-16 A-1／A-3
	const bool a1 = (g_skipf_b & 2) != 0;
	const bool a3 = pb && (g_skipf_b & 4) != 0;
	const bool aih_on = !DST && (aih != nullptr);   // ★ 11-21 反單應
	// ★ 11-21 晚 #9 齊次性：lean 步深度不進 loss => 每個配對 p'·g = 0（gz 就是這樣定義的）=> Σ_pairs [dx q0·g + dy q1·g + iz gz] = 0
	//   => Σ gz = -(q0·a0 + q1·a1)/iz（a0 = Σ dx g、a1 = Σ dy g）：g[11] 不歸約，aihToTransGradCUDA 補回
	const bool aih_hom = aih_on && (g_skipf_b & 32);
	__shared__ float4 collected_box[BLOCK_SIZE];
	__shared__ unsigned char collected_m[BLOCK_SIZE];
	const int wid = warp.meta_group_rank();
	const float sx0 = (float)pix_min.x + 0.5f, sx1 = (float)pix_min.x + 15.5f;
	const float sy0 = (float)pix_min.y + 2.f * wid + 0.5f, sy1 = sy0 + 1.f;

	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;
	uint32_t contributor = toDo;
	float accum_rec[C] = { 0 };
	float dL_dpixel[C] = { 0 };
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
	float bg_dot_dpixel = 0;
	for (int i = 0; i < C; i++)
		bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
	float last_alpha = 0;
	float last_color[C] = { 0 };
	// ★ 2026-10-19 DST：distortion 的上游梯度與 forward（MODE 5）存下的累積量
	const float dL_dreg = (DST && inside) ? dL_depths[DISTORTION_OFFSET * H * W + pix_id] : 0.f;
	const float final_D = (DST && inside) ? final_Ts[pix_id + H * W] : 0.f;
	const float final_D2 = (DST && inside) ? final_Ts[pix_id + 2 * H * W] : 0.f;
	const float final_A = 1 - T_final;
	float last_dL_dT = 0.f;
	float nor_sink = 0.f;

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		const int q = span - progress - 1;                          // 這個執行緒負責的配對在 tile 清單中的位置
		bool keep = progress < span;
		if (pb && keep) keep = pair_used[range.x + q] != 0;
		int slot = block.thread_rank();
		int nj = min(BLOCK_SIZE, toDo);
		if (pb) {
			// 依 thread_rank 順序（＝原處理順序）做 block 內前綴和
			const unsigned m = warp.ballot(keep);
			if (warp.thread_rank() == 0) s_wcnt[warp.meta_group_rank()] = __popc(m);
			block.sync();
			int off = 0, tot = 0;
			for (int w = 0; w < BLOCK_SIZE / 32; w++) { if (w < (int)warp.meta_group_rank()) off += s_wcnt[w]; tot += s_wcnt[w]; }
			slot = off + __popc(m & ((1u << warp.thread_rank()) - 1u));
			nj = tot;
		}
		if (keep)
		{
			const int coll_id = point_list[range.x + q];
			collected_id[slot] = coll_id;
			collected_q[slot] = q;
			collected_xy[slot] = points_xy_image[coll_id];
			collected_normal_opacity[slot] = normal_opacity[coll_id];
			if (aih_on) {   // ★ 11-21
				const float* A = aih + 9 * coll_id;
				collected_Tu[slot] = {A[0], A[1], A[2]};
				collected_Tv[slot] = {A[3], A[4], A[5]};
				collected_Tw[slot] = {A[6], A[7], A[8]};
			} else {
			collected_Tu[slot] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[slot] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[slot] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
			}
			for (int c = 0; c < C; c++)
				collected_colors[c * BLOCK_SIZE + slot] = colors[coll_id * C + c];
			if (a3) collected_m[slot] = pair_used[range.x + q];
			if (a1) {
				const float op = normal_opacity[coll_id].w;
				float4 bx = make_float4(-1e30f, 1e30f, -1e30f, 1e30f);
				if (op > 1.0f / 255.0f) {
					const float RE = sqrtf(fmaxf(2.f * logf(255.f * op), 1e-12f));
					float2 cc, ce;
					if (computeAABB_R_b(transMats + 9 * coll_id, RE, cc, ce)) {
						const float2 xy0 = points_xy_image[coll_id]; const float fs = FILTER_SIZE_C * RE;
						bx = make_float4(fminf(cc.x - ce.x, xy0.x - fs) - 1.f, fmaxf(cc.x + ce.x, xy0.x + fs) + 1.f,
						                 fminf(cc.y - ce.y, xy0.y - fs) - 1.f, fmaxf(cc.y + ce.y, xy0.y + fs) + 1.f);
					}
				}
				if (THK) { const float2 e = g_thk_ext_b[coll_id]; bx.x -= e.x; bx.y += e.x; bx.z -= e.y; bx.w += e.y; }   // ★ 11-29 固定厚度
				collected_box[slot] = bx;
			}
		}
		if (RED) {
			for (int k = 0; k < NG; k++) s_g[k][block.thread_rank()] = 0.f;
			s_cnt[block.thread_rank()] = 0;
		}
		block.sync();

		for (int j = 0; j < nj; j++)
		{
			contributor--;
			// 擠壓後用原始序號；未擠壓時 collected_q 沒寫 => 沿用遞減的 contributor（舊行為一字不變）
			const uint32_t cq = pb ? (uint32_t)collected_q[j] : contributor;
			// ★ 2026-11-16 A-1／A-3：整個 warp 一致的跳過（位元／盒子對同一個 warp 相同 => 不會在 warp 集體操作前分歧）
			if (a3 && !((collected_m[j] >> wid) & 1)) continue;
			if (a1) { const float4 b = collected_box[j]; if (b.y < sx0 || b.x > sx1 || b.w < sy0 || b.z > sy1) continue; }
			// 每個 lane 都要走到歸約點（warp 集體操作）=> 用 valid 取代原本的 continue
			bool valid = inside && (cq < (uint32_t)last_contributor);
			float g[NG];
			for (int k = 0; k < NG; k++) g[k] = 0.f;
			if (valid) {
				const float3 Tu = collected_Tu[j], Tv = collected_Tv[j], Tw = collected_Tw[j];
				float3 k3, l3, p; float dxp = 0.f, dyp = 0.f;
				if (aih_on) {   // ★ 11-21 反單應：p' = (0,0,1/Z_c) + dx q0 + dy q1（不需要 k、l）
					dxp = pixf.x - Tw.x; dyp = pixf.y - Tw.y;
					p = make_float3(dxp * Tu.x + dyp * Tv.x, dxp * Tu.y + dyp * Tv.y, Tw.z + dxp * Tu.z + dyp * Tv.z);
				} else {
				k3 = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
				l3 = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
				p = crossProduct(k3, l3);
				}
#if BACKFACE_CULL
				if (p.z == PZ_ZERO) valid = false;
#endif
				if (valid) {
					const float wz = aih_on ? 1.0f / p.z : 0.f;   // ★ 11-21 交點深度（反單應時＝1/p'.z）
					const float2 s = aih_on ? make_float2(p.x * wz, p.y * wz) : float2{p.x / p.z, p.y / p.z};
					float rho3d = (s.x * s.x + s.y * s.y);
					float4 thk = make_float4(0.f, 0.f, 0.f, 0.f);   // ★ 11-29 固定厚度（THK＝false 時整段不存在）
					if (THK) { thk = g_thk_b[collected_id[j]]; rho3d = thickRho(s, rho3d, thk); }
					const float2 xy = collected_xy[j];
					const float2 d = {xy.x - pixf.x, xy.y - pixf.y};
					const float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y);
					const float rho = min(rho3d, rho2d);
					const float c_d = aih_on ? ((rho3d <= rho2d) ? wz : 1.0f / Tw.z)
					                         : ((rho3d <= rho2d) ? (s.x * Tw.x + s.y * Tw.y) + Tw.z : Tw.z);
					const float4 nor_o = collected_normal_opacity[j];
					const float power = -0.5f * rho;
					const float G = exp(power);
					const float alpha = min(g_alpha_max_b, nor_o.w * G);
#ifndef BWD_NEAR_LIKE_FWD
#define BWD_NEAR_LIKE_FWD 0
#endif
					// ★ 2026-10-16 診斷：forward 一律用交點深度判近平面（forward.cu），backward 歷來用 c_d（濾波分支是 Tw.z）=> 不一致。
					//   BWD_NEAR_LIKE_FWD=1 改成與 forward 相同（只為驗證配對 bit 的梯度差來源；預設 0＝舊行為）
					// ★ 11-16 A-3（逐 warp 配對位元）開著時近平面判準一律跟 forward 一樣：否則 forward 判掉、沒混合的側對面元，
					//   backward 還會算它的梯度（現有配對 bit 的梯度差就是這個；BWD_NEAR_LIKE_FWD 1 時與雜訊同級）
					const float near_d = (BWD_NEAR_LIKE_FWD || a3) ? (aih_on ? wz : ((s.x * Tw.x + s.y * Tw.y) + Tw.z)) : c_d;
					if (near_d < NEAR_C || power > 0.0f || alpha < 1.0f / 255.0f) valid = false;
					if (valid) {
						T = T / (1.f - alpha);
						const float dchannel_dcolor = alpha * T;
						if (!TEX && !RAC && dchannel_dcolor < g_bwd_wmin_b) {   // ★ 12-06 反向截斷：只更新往前傳的狀態，不算也不回傳這個配對的梯度
							for (int ch = 0; ch < C; ch++) {
								accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
								last_color[ch] = collected_colors[ch * BLOCK_SIZE + j];
							}
							if (DST) {
								const float m_d = NDC_MAP(c_d);
#if DETACH_WEIGHT
								const float dL_dweight = 0.f;
#else
								const float dL_dweight = (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;
#endif
								last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
							}
							last_alpha = alpha;
							valid = false;
						} else {
						float dL_dalpha = 0.0f;
						// ★ 11-28 面內亮度漸變（TEX＝false 時這段整個不存在）
						float tf = 1.f, dL_dtf = 0.f; float2 tg = {0.f, 0.f}; bool tex_grad = false;
						if (TEX && rho3d <= rho2d) {
							tg = g_tex_b[collected_id[j]];
							const float u = 1.f + tg.x * s.x + tg.y * s.y;
							tf = fmaxf(0.f, u); tex_grad = (u > 0.f);
						}
						if (!TEX) {
						float rr = 0.f;                                                   // ★ 11-29 RAC（RAC＝false 時編譯器整段消掉）
						const float tbg = RAC ? T_final / (1.f - alpha) : 0.f;
						for (int ch = 0; ch < C; ch++) {
							const float c = collected_colors[ch * BLOCK_SIZE + j];
							accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
							last_color[ch] = c;
							dL_dalpha += (c - accum_rec[ch]) * dL_dpixel[ch];
							g[ch] = dchannel_dcolor * dL_dpixel[ch];
							if (RAC) { const float dd = T * (c - accum_rec[ch]) - tbg * bg_color[ch]; rr += dd * dd; }
						}
						if (RAC) g[NG - 1] = alpha * alpha * rr;
						} else {
						for (int ch = 0; ch < C; ch++) {
							const float c = collected_colors[ch * BLOCK_SIZE + j];
							const float cp = c * tf;
							accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
							last_color[ch] = cp;
							dL_dalpha += (cp - accum_rec[ch]) * dL_dpixel[ch];
							g[ch] = dchannel_dcolor * tf * dL_dpixel[ch];
							dL_dtf += c * dL_dpixel[ch];
						}
						dL_dtf *= dchannel_dcolor;
						}
						float dL_dz = 0.0f;
						if (DST) {
							// 與 renderCUDA<GEOM=true> 的 distortion 部分逐字相同
							float m_d = NDC_MAP(c_d);
							float dmd_dd = NDC_DMD(c_d);
							float dL_dweight = 0;
#if DETACH_WEIGHT
							dL_dweight += 0;
#else
							dL_dweight += (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;
#endif
							dL_dalpha += dL_dweight - last_dL_dT;
							last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
							float dL_dmd = 2.0f * (T * alpha) * (m_d * final_A - final_D) * dL_dreg;
							dL_dz += dL_dmd * dmd_dd;
						}
						dL_dalpha *= T;
						last_alpha = alpha;
						dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;
						const float satg = (g_sat_grad_b && nor_o.w * G > g_alpha_max_b) ? 0.f : 1.f;   // ★ 11-29 截斷的配對不回傳 G／opacity 梯度
						const float dL_dG = nor_o.w * dL_dalpha * satg;
						if (rho3d <= rho2d) {
							float2 dL_ds = DST ? float2{ dL_dG * -G * s.x + dL_dz * Tw.x, dL_dG * -G * s.y + dL_dz * Tw.y }
							                   : float2{ dL_dG * -G * s.x, dL_dG * -G * s.y };
							if (THK && thk.w > 0.f) {   // ★ 11-29 固定厚度：rho' 對 s 與 C 的導數（取代 |s|^2 的 2s）
								float2 drs; float3 drc; thickRhoGrad(s, rho3d, thk, drs, drc);
								const float dL_drho = -0.5f * dL_dG * G;
								dL_ds = DST ? float2{ dL_drho * drs.x + dL_dz * Tw.x, dL_drho * drs.y + dL_dz * Tw.y } : float2{ dL_drho * drs.x, dL_drho * drs.y };
								g[OPT_NG] = dL_drho * drc.x; g[OPT_NG + 1] = dL_drho * drc.y; g[OPT_NG + 2] = dL_drho * drc.z;
							}
							if (ABS) g[14] = fabsf(dL_ds.x) + fabsf(dL_ds.y);
							if (TEX && tex_grad) {   // ★ 11-28 顏色斜率推交點（|g| 照舊不含這項）
								dL_ds.x += dL_dtf * tg.x; dL_ds.y += dL_dtf * tg.y;
								g[NG - 2] = dL_dtf * s.x; g[NG - 1] = dL_dtf * s.y;
							}
							if (aih_on) {   // ★ 11-21 dL/dp'（同原本 dL_dp 的形式，1/p.z 換成 wz）；9 格＝dx·g、dy·g、g
								const float gx = dL_ds.x * wz, gy = dL_ds.y * wz;
								const float gz = -(gx * s.x + gy * s.y);
								g[3] = dxp * gx; g[4] = dxp * gy; g[5] = dxp * gz;
								g[6] = dyp * gx; g[7] = dyp * gy; g[8] = dyp * gz;
								g[9] = gx; g[10] = gy; g[11] = gz;
							} else {
							const float dsx_pz = dL_ds.x / p.z;
							const float dsy_pz = dL_ds.y / p.z;
							const float3 dL_dp = {dsx_pz, dsy_pz, -(dsx_pz * s.x + dsy_pz * s.y)};
							const float3 dL_dk = crossProduct(l3, dL_dp);
							const float3 dL_dl = crossProduct(dL_dp, k3);
							g[3] = -dL_dk.x; g[4] = -dL_dk.y; g[5] = -dL_dk.z;
							g[6] = -dL_dl.x; g[7] = -dL_dl.y; g[8] = -dL_dl.z;
							g[9]  = pixf.x * dL_dk.x + pixf.y * dL_dl.x;
							g[10] = pixf.x * dL_dk.y + pixf.y * dL_dl.y;
							g[11] = pixf.x * dL_dk.z + pixf.y * dL_dl.z;
							if (DST) { g[9] += dL_dz * s.x; g[10] += dL_dz * s.y; g[11] += dL_dz * 1.0f; }
							}
						} else {
							g[12] = dL_dG * (-G * FILTER_INV_SQ_C * d.x);
							g[13] = dL_dG * (-G * FILTER_INV_SQ_C * d.y);
							if (DST) g[11] = dL_dz;   // 次像素分支：深度梯度進 transMat[8]（同 GEOM 路徑）
						}
						g[15] = G * dL_dalpha * satg;
						}   // ★ 12-06 反向截斷 else 結束
					}
				}
			}
			const int gid = collected_id[j];
#ifndef BWD_TIMING_NOR
#define BWD_TIMING_NOR 0
#endif
			// ★ 2026-10-24 純計時（預設 0）：BWD_TIMING_NOR=1 拿掉歸約與 atomic（梯度是錯的），只量「逐配對的計算」本身
			//   => 與正常版的差＝歸約／atomic 的成本＝逐顆平行 backward 最多能省的上限
			if (BWD_TIMING_NOR) {
				if (valid) { float sm = 0.f; for (int k = 0; k < NG; k++) sm += g[k]; nor_sink += sm; }
				continue;
			}
			if (RED) {
				const unsigned m = warp.ballot(valid);
				if (m == 0) continue;
				if (__popc(m) >= 3) {
					for (int k = 0; k < NG; k++) {
						if (!ABS && k == 14) continue;
						if (aih_hom && k == 11) continue;   // ★ 11-21 晚 #9
						const float v = cg::reduce(warp, g[k], cg::plus<float>());
						if (warp.thread_rank() == 0 && v != 0.f) atomicAdd(&s_g[k][j], v);
					}
					if (warp.thread_rank() == 0) atomicAdd(&s_cnt[j], 1);
				} else if (valid) {
					for (int k = 0; k < NG; k++)
						if (g[k] != 0.f && !(aih_hom && k == 11)) atomicAdd(&s_g[k][j], g[k]);
					atomicAdd(&s_cnt[j], 1);
				}
			} else if (valid) {
				for (int ch = 0; ch < C; ch++) atomicAdd(&dL_dcolors[gid * C + ch], g[ch]);
				if (g[12] != 0.f || g[13] != 0.f) {
					atomicAdd(&dL_dmean2D[gid].x, g[12]);
					atomicAdd(&dL_dmean2D[gid].y, g[13]);
					if (DST && g[11] != 0.f) atomicAdd(&dL_dtransMat[gid * 9 + 8], g[11]);
				} else {
					for (int k = 0; k < 9; k++) if (!(aih_hom && k == 8)) atomicAdd(&dL_dtransMat[gid * 9 + k], g[3 + k]);
#if ABSGRAD
					if (ABS) atomicAdd(&dL_dmean2D[gid].z, g[14]);
#endif
				}
				atomicAdd(&dL_dopacity[gid], g[15]);
				if (TEX && (g[NG - 2] != 0.f || g[NG - 1] != 0.f)) { atomicAdd(&g_dtex_b[gid].x, g[NG - 2]); atomicAdd(&g_dtex_b[gid].y, g[NG - 1]); }
				if (RAC && g[NG - 1] != 0.f) atomicAdd(&g_racc_b[gid], g[NG - 1]);   // ★ 11-29 移除影響
				if (THK && (g[OPT_NG] != 0.f || g[OPT_NG + 1] != 0.f || g[OPT_NG + 2] != 0.f)) {   // ★ 11-29 固定厚度
					atomicAdd(&g_dthk_b[gid].x, g[OPT_NG]); atomicAdd(&g_dthk_b[gid].y, g[OPT_NG + 1]); atomicAdd(&g_dthk_b[gid].z, g[OPT_NG + 2]); }
			}
		}
		if (RED) {
			block.sync();
			const int t = block.thread_rank();
			if ((pb ? (t < nj) : (progress < span)) && s_cnt[t] > 0) {
				const int gid = collected_id[t];
				for (int ch = 0; ch < C; ch++) if (s_g[ch][t] != 0.f) atomicAdd(&dL_dcolors[gid * C + ch], s_g[ch][t]);
				for (int k = 0; k < 9; k++) if (s_g[3 + k][t] != 0.f) atomicAdd(&dL_dtransMat[gid * 9 + k], s_g[3 + k][t]);
				if (s_g[12][t] != 0.f) atomicAdd(&dL_dmean2D[gid].x, s_g[12][t]);
				if (s_g[13][t] != 0.f) atomicAdd(&dL_dmean2D[gid].y, s_g[13][t]);
#if ABSGRAD
				if (ABS && s_g[14][t] != 0.f) atomicAdd(&dL_dmean2D[gid].z, s_g[14][t]);
#endif
				if (s_g[15][t] != 0.f) atomicAdd(&dL_dopacity[gid], s_g[15][t]);
				if (TEX) {
					if (s_g[NG - 2][t] != 0.f) atomicAdd(&g_dtex_b[gid].x, s_g[NG - 2][t]);
					if (s_g[NG - 1][t] != 0.f) atomicAdd(&g_dtex_b[gid].y, s_g[NG - 1][t]);
				}
				if (RAC && s_g[NG - 1][t] != 0.f) atomicAdd(&g_racc_b[gid], s_g[NG - 1][t]);   // ★ 11-29 移除影響
				if (THK) {   // ★ 11-29 固定厚度
					if (s_g[OPT_NG][t] != 0.f) atomicAdd(&g_dthk_b[gid].x, s_g[OPT_NG][t]);
					if (s_g[OPT_NG + 1][t] != 0.f) atomicAdd(&g_dthk_b[gid].y, s_g[OPT_NG + 1][t]);
					if (s_g[OPT_NG + 2][t] != 0.f) atomicAdd(&g_dthk_b[gid].z, s_g[OPT_NG + 2][t]);
				}
			}
		}
	}
	if (BWD_TIMING_NOR && nor_sink == 1.2345e-30f) dL_dopacity[0] = nor_sink;   // 讓編譯器留著逐配對計算
}

inline __device__ void computeTransMat(
	const glm::vec3 & p_world,
	const glm::vec4 & quat,
	const glm::vec2 & scale,
	const float* viewmat,
	const float4 & intrins,
	float tan_fovx, 
	float tan_fovy,
	const float* transMat,
	const float* dL_dtransMat,
	const float* dL_dnormal3D,
	glm::vec3 & dL_dmean3D,
	glm::vec2 & dL_dscale,
	glm::vec4 & dL_drot
) {
	// camera information 
	const glm::mat3 W = glm::mat3(
		viewmat[0],viewmat[1],viewmat[2],
		viewmat[4],viewmat[5],viewmat[6],
		viewmat[8],viewmat[9],viewmat[10]
	); // viewmat 

	const glm::vec3 cam_pos = glm::vec3(viewmat[12], viewmat[13], viewmat[14]); // camera center
	const glm::mat4 P = glm::mat4(
		intrins.x, 0.0, 0.0, 0.0,
		0.0, intrins.y, 0.0, 0.0,
		intrins.z, intrins.w, 1.0, 1.0,
		0.0, 0.0, 0.0, 0.0
	);

	glm::mat3 S = scale_to_mat({scale.x, scale.y, 1.0f}, 1.0f);
	glm::mat3 R = quat_to_rotmat(quat);
	glm::mat3 RS = R * S;
	glm::vec3 p_view = W * p_world + cam_pos;
	glm::mat3 M = glm::mat3(W * RS[0], W * RS[1], p_view);


	glm::mat4x3 dL_dT = glm::mat4x3(
		dL_dtransMat[0], dL_dtransMat[1], dL_dtransMat[2],
		dL_dtransMat[3], dL_dtransMat[4], dL_dtransMat[5],
		dL_dtransMat[6], dL_dtransMat[7], dL_dtransMat[8],
		0.0, 0.0, 0.0
	);

	glm::mat3x4 dL_dM_aug = glm::transpose(P) * glm::transpose(dL_dT);
	glm::mat3 dL_dM = glm::mat3(
		glm::vec3(dL_dM_aug[0]),
		glm::vec3(dL_dM_aug[1]),
		glm::vec3(dL_dM_aug[2])
	);

	glm::mat3 W_t = glm::transpose(W);
	glm::mat3 dL_dRS = W_t * dL_dM;
	glm::vec3 dL_dRS0 = dL_dRS[0];
	glm::vec3 dL_dRS1 = dL_dRS[1];
	glm::vec3 dL_dpw = dL_dRS[2];
	glm::vec3 dL_dtn = W_t * glm::vec3(dL_dnormal3D[0], dL_dnormal3D[1], dL_dnormal3D[2]);

#if DUAL_VISIABLE
	glm::vec3 tn = W*R[2];
	float cos = glm::dot(-tn, M[2]);
	float multiplier = cos > 0 ? 1 : -1;
	dL_dtn *= multiplier;
#endif

	glm::mat3 dL_dR = glm::mat3(
		dL_dRS0 * glm::vec3(scale.x),
		dL_dRS1 * glm::vec3(scale.y),
		dL_dtn
	);

	dL_drot = quat_to_rotmat_vjp(quat, dL_dR);
	dL_dscale = glm::vec2(
		(float)glm::dot(dL_dRS0, R[0]),
		(float)glm::dot(dL_dRS1, R[1])
	);

	dL_dmean3D = dL_dpw;
}



// ★ 2026-10-24 SHMODE：0＝原 kernel（SH 串接、寫 dL_dshs）；1＝SH 分開存放、梯度分兩個陣列寫（dc／rest）；2＝（11-21 晚）高階 SH 走可觀測子空間基底。
//   SHMODE=0 時程式路徑與原版相同。SH 的 Adam 融進 backward 走另一個 kernel（preprocessShAdamCUDA）。
template<int C, int SHMODE>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means3D,
	const float* transMats,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec2* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, 
	const float focal_y,
	const float tan_fovx,
	const float tan_fovy,
	const float pp_shifty,
	const glm::vec3* campos, 
	// grad input
	const float* dL_dtransMats,
	const float* dL_dnormal3Ds,
	float* dL_dcolors,
	float* dL_dshs,
	// grad output
	glm::vec3* dL_dmean3Ds,
	glm::vec2* dL_dscales,
	glm::vec4* dL_drots,
	const float* shs_rest,
	float* dL_dshs_rest)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	const float* transMat = &(transMats[9 * idx]);
	const float* dL_dtransMat = &(dL_dtransMats[9 * idx]);
	const float* dL_dnormal3D = &(dL_dnormal3Ds[3 * idx]);

	glm::vec3 p_world = glm::vec3(means3D[idx].x, means3D[idx].y, means3D[idx].z);
	float4 intrins = {focal_x, focal_y, focal_x * tan_fovx, focal_y * tan_fovy + pp_shifty};

	glm::vec3 dL_dmean3D;
	glm::vec2 dL_dscale;
	glm::vec4 dL_drot;
	computeTransMat(
		p_world,
		rotations[idx],
		scales[idx],
		viewmatrix,
		intrins,
		tan_fovx,
		tan_fovy,
		transMat, 
		dL_dtransMat,
		dL_dnormal3D,
		dL_dmean3D, 
		dL_dscale,
		dL_drot
	);
	// update 
	dL_dmean3Ds[idx] = dL_dmean3D;
	dL_dscales[idx] = dL_dscale;
	dL_drots[idx] = dL_drot;

	if (SHMODE == 0) {
	if (shs)
		computeColorFromSH(idx, D, M, (glm::vec3*)means3D, *campos, shs, clamped, (glm::vec3*)dL_dcolors, (glm::vec3*)dL_dmean3Ds, (glm::vec3*)dL_dshs);
	} else if (SHMODE == 2) {   // ★ 11-21 晚 SH 可觀測子空間基底：rest 存 K 個係數（M＝1＋K 是儲存步距）
		glm::vec3 g[16];
		glm::vec3 rr[15];
		shBasisExpand(shs_rest, idx, rr);
		computeColorFromSHSplitBwdRR(idx, D, (glm::vec3*)means3D, *campos, shs, rr, clamped,
			(glm::vec3*)dL_dcolors, (glm::vec3*)dL_dmean3Ds, g);
		((glm::vec3*)dL_dshs)[idx] = g[0];
		glm::vec3 ga[15];
		shBasisReduce(g, ga);
		const int K = c_shK_b;
		if (c_shW_b) {   // ★ 11-29 白色秩 1：三個色版的梯度加總成一個
			for (int j = 0; j < K; j++)
				dL_dshs_rest[idx * K + j] = ga[j].x + ga[j].y + ga[j].z;
		} else
		for (int j = 0; j < K; j++)
			((glm::vec3*)dL_dshs_rest)[idx * K + j] = ga[j];
	} else {
		glm::vec3 g[16];
		computeColorFromSHSplitBwd(idx, D, M, (glm::vec3*)means3D, *campos, shs, shs_rest, clamped,
			(glm::vec3*)dL_dcolors, (glm::vec3*)dL_dmean3Ds, g);
		((glm::vec3*)dL_dshs)[idx] = g[0];
		const int nk = (D + 1) * (D + 1);       // 與原版相同：只寫有算的係數（其餘維持呼叫端的 0）
		for (int k = 1; k < nk && k < M; k++)
			((glm::vec3*)dL_dshs_rest)[idx * (M - 1) + (k - 1)] = g[k];
	}
}

// ★ 2026-10-24 SH 的 Adam 融進 backward（sh_adam.h）：逐顆前處理 backward＋SH 的 Adam，一個 block 128 顆。
//   每條執行緒算自己那顆的幾何梯度與 16 個 SH 係數的梯度，SH 梯度先放進 shared memory；
//   block 同步後，整個 block 依記憶體順序合併讀寫這 128 顆連續的 p／m／v（第一版每顆自己跨步更新 48 個 float，
//   沒有合併存取 => 比獨立的 FusedAdam 慢 3.5 倍，本機 1.29M 顆 backward +44 ms）。
//   看不到的顆粒（radii == 0）梯度 0，照樣做 Adam（＝稠密 Adam）。
//   高階 SH 每 k 步才更新（sh_rest_interval，A.acc_rest 非 nullptr）：rest 的梯度在 acc_rest 累加（acc + g，與 autograd
//   累加順序相同），A.apply_rest 那一步用累加和走 Adam 並歸零；dc 每步都更新（同 Python 版只跳過 shs_rest 那組）。
//   dbg_ddc／dbg_drest 非 nullptr（驗證）：把用到的梯度也寫出來。
#define SHA_T 128
template<int C, bool BASIS = false>   // ★ 11-21 晚 BASIS：高階 SH 走可觀測子空間基底（M＝1＋K）
__global__ void __launch_bounds__(SHA_T) preprocessShAdamCUDA(
	int P, int D, int M,
	const float3* means3D,
	const float* transMats,
	const int* radii,
	float* shs_dc,
	float* shs_rest,
	const bool* clamped,
	const glm::vec2* scales,
	const glm::vec4* rotations,
	const float* viewmatrix,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy, const float pp_shifty,
	const glm::vec3* campos,
	const float* dL_dtransMats,
	const float* dL_dnormal3Ds,
	const float* dL_dcolors,
	glm::vec3* dL_dmean3Ds,
	glm::vec2* dL_dscales,
	glm::vec4* dL_drots,
	float* dbg_ddc,
	float* dbg_drest,
	const ShAdamArgs A)
{
	__shared__ float s_g[SHA_T * 48];
	const int t = threadIdx.x;
	const int base = blockIdx.x * SHA_T;
	const int idx = base + t;
	const bool W = BASIS && c_shW_b;           // ★ 11-29 白色秩 1：rest 每顆 K 個（不是 3K 個）
	const int G = W ? 3 + (M - 1) : 3 * M;
	glm::vec3 g[16];
	for (int k = 0; k < 16; k++) g[k] = glm::vec3(0.f);
	if (idx < P && radii[idx] > 0) {
		const float* transMat = &(transMats[9 * idx]);
		const float* dL_dtransMat = &(dL_dtransMats[9 * idx]);
		const float* dL_dnormal3D = &(dL_dnormal3Ds[3 * idx]);
		glm::vec3 p_world = glm::vec3(means3D[idx].x, means3D[idx].y, means3D[idx].z);
		float4 intrins = {focal_x, focal_y, focal_x * tan_fovx, focal_y * tan_fovy + pp_shifty};
		glm::vec3 dL_dmean3D;
		glm::vec2 dL_dscale;
		glm::vec4 dL_drot;
		computeTransMat(p_world, rotations[idx], scales[idx], viewmatrix, intrins, tan_fovx, tan_fovy, transMat,
			dL_dtransMat, dL_dnormal3D, dL_dmean3D, dL_dscale, dL_drot);
		dL_dmean3Ds[idx] = dL_dmean3D;
		dL_dscales[idx] = dL_dscale;
		dL_drots[idx] = dL_drot;
		if (BASIS) {
			glm::vec3 rr[15];
			shBasisExpand(shs_rest, idx, rr);
			computeColorFromSHSplitBwdRR(idx, D, (glm::vec3*)means3D, *campos, shs_dc, rr, clamped,
				(const glm::vec3*)dL_dcolors, dL_dmean3Ds, g);
			glm::vec3 ga[15];
			shBasisReduce(g, ga);
			for (int j = 0; j < c_shK_b; j++) g[1 + j] = ga[j];   // 下面依 M＝1＋K 寫 s_g：g[0]＝dc、g[1..K]＝a
		} else
		computeColorFromSHSplitBwd(idx, D, M, (glm::vec3*)means3D, *campos, shs_dc, shs_rest, clamped,
			(const glm::vec3*)dL_dcolors, dL_dmean3Ds, g);
	}
	s_g[t * G + 0] = g[0].x;
	s_g[t * G + 1] = g[0].y;
	s_g[t * G + 2] = g[0].z;
	for (int k = 1; k < M; k++) {
		if (W) {
			s_g[t * G + 3 + (k - 1)] = g[k].x + g[k].y + g[k].z;
		} else {
			s_g[t * G + 3 * k + 0] = g[k].x;
			s_g[t * G + 3 * k + 1] = g[k].y;
			s_g[t * G + 3 * k + 2] = g[k].z;
		}
	}
	__syncthreads();
	const int n = min(SHA_T, P - base);
	for (int e = t; e < 3 * n; e += SHA_T) {
		const int64_t gi = (int64_t)base * 3 + e;
		const float gg = s_g[(e / 3) * G + (e % 3)];
		if (dbg_ddc != nullptr) dbg_ddc[gi] = gg;
		shAdam1(shs_dc[gi], gg, A.m_dc[gi], A.v_dc[gi], A.b1, A.omb1, A.b2, A.omb2, A.eps, A.ss_dc, A.bc2s_dc);
	}
	const int R3 = G - 3;
	for (int e = t; e < R3 * n; e += SHA_T) {
		const int64_t gi = (int64_t)base * R3 + e;
		const float gg = s_g[(e / R3) * G + 3 + (e % R3)];
		if (dbg_drest != nullptr) dbg_drest[gi] = gg;
		if (A.acc_rest != nullptr) {
			const float a = A.acc_rest[gi] + gg;
			if (A.apply_rest) {
				shAdam1(shs_rest[gi], a, A.m_rest[gi], A.v_rest[gi], A.b1, A.omb1, A.b2, A.omb2, A.eps, A.ss_rest, A.bc2s_rest);
				A.acc_rest[gi] = 0.f;
			} else {
				A.acc_rest[gi] = a;
			}
		} else {
			shAdam1(shs_rest[gi], gg, A.m_rest[gi], A.v_rest[gi], A.b1, A.omb1, A.b2, A.omb2, A.eps, A.ss_rest, A.bc2s_rest);
		}
	}
}

// ★ 2026-11-21 反單應交點的梯度換算（每顆一次；取代原本每配對的兩次外積）。
//   render 存的是 a0 = Σ dx·g、a1 = Σ dy·g、a2 = Σ g（g = dL/dp'），p' = Q (x, y, 1)、Q = M^{-1} 的三欄 q0 q1 q2：
//     dL/dQ 的三欄 = (a0 + x_mu a2, a1 + y_mu a2, a2)；q2 = (0, 0, 1/Z_c) - x_mu q0 - y_mu q1
//     dL/dM = -Q^T (dL/dQ) Q^T（反矩陣的微分），M 的列＝Tu, Tv, Tw（transMat[3r + c] = M[r][c]）
//   CPU 驗證（float64 對 autograd 相對誤差 1e-14）：tools/probe/invhomog_verify_1121.py
__global__ void aihToTransGradCUDA(int P, const int* radii, const float* aih, float* dL_dtransMats, const bool hom)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0)) return;
	const float* A = aih + 9 * idx;
	float* Gp = dL_dtransMats + 9 * idx;
	const glm::vec3 q0(A[0], A[1], A[2]), q1(A[3], A[4], A[5]);
	const float xm = A[6], ym = A[7], iz = A[8];
	const glm::vec3 a0(Gp[0], Gp[1], Gp[2]), a1(Gp[3], Gp[4], Gp[5]);
	// ★ 11-21 晚 #9：沒有歸約的 Σ gz 由齊次性補回
	const glm::vec3 a2(Gp[6], Gp[7], hom ? -(glm::dot(q0, a0) + glm::dot(q1, a1)) / iz : Gp[8]);
	// v2（錨定換算）：p' = Qt (dx, dy, 1)、Qt = [q0, q1, (0,0,1/Z_c)] = M̃^{-1}、M̃ = A^{-1} M（Tu - x_mu Tw、Tv - y_mu Tw、Tw）
	//   dL/dM̃ = -Qt^T (a0 a1 a2) Qt^T；dL/dM = A^{-T} dL/dM̃ => 第 0、1 列不變，第 2 列（Tw）= D2 - x_mu D0 - y_mu D1。
	//   v1（先還原未錨定的 Q、G 再相乘）會讓 x_mu≈800 的大項在乘積裡相消：CPU 量 dL/dT 誤差 p99 3.2e-4（原寫法 1.5e-4、v2 7.2e-5）
	const glm::mat3 Qt(q0, q1, glm::vec3(0.f, 0.f, iz));        // glm 欄優先：Qt[c] = 第 c 欄
	const glm::mat3 Ga(a0, a1, a2);
	const glm::mat3 QtT = glm::transpose(Qt);
	const glm::mat3 D = -(QtT * Ga * QtT);                        // D[c][r] = 第 r 列第 c 欄
	for (int c = 0; c < 3; c++) {
		Gp[0 + c] = D[c][0];
		Gp[3 + c] = D[c][1];
		Gp[6 + c] = D[c][2] - xm * D[c][0] - ym * D[c][1];
	}
}

__global__ void computeAABB(int P, 
	const int * radii,
	const float W, const float H,
	const float * transMats,
	float3 * dL_dmean2Ds,
	float *dL_dtransMats) {
	
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;
	
	const float* transMat = transMats + 9 * idx;

	const float3 dL_dmean2D = dL_dmean2Ds[idx];
	glm::mat4x3 T = glm::mat4x3(
		transMat[0], transMat[1], transMat[2],
		transMat[3], transMat[4], transMat[5],
		transMat[6], transMat[7], transMat[8],
		transMat[6], transMat[7], transMat[8]
	);

	float d = glm::dot(glm::vec3(1.0, 1.0, -1.0), T[3] * T[3]);
	glm::vec3 f = glm::vec3(1.0, 1.0, -1.0) * (1.0f / d);

	glm::vec3 p = glm::vec3(
		glm::dot(f, T[0] * T[3]),
		glm::dot(f, T[1] * T[3]), 
		glm::dot(f, T[2] * T[3]));

	glm::vec3 dL_dT0 = dL_dmean2D.x * f * T[3];
	glm::vec3 dL_dT1 = dL_dmean2D.y * f * T[3];
	glm::vec3 dL_dT3 = dL_dmean2D.x * f * T[0] + dL_dmean2D.y * f * T[1];
	glm::vec3 dL_df = (dL_dmean2D.x * T[0] * T[3]) + (dL_dmean2D.y * T[1] * T[3]);
	float dL_dd = glm::dot(dL_df, f) * (-1.0 / d);
	glm::vec3 dd_dT3 = glm::vec3(1.0, 1.0, -1.0) * T[3] * 2.0f;
	dL_dT3 += dL_dd * dd_dT3;
	dL_dtransMats[9 * idx + 0] += dL_dT0.x;
	dL_dtransMats[9 * idx + 1] += dL_dT0.y;
	dL_dtransMats[9 * idx + 2] += dL_dT0.z;
	dL_dtransMats[9 * idx + 3] += dL_dT1.x;
	dL_dtransMats[9 * idx + 4] += dL_dT1.y;
	dL_dtransMats[9 * idx + 5] += dL_dT1.z;
	dL_dtransMats[9 * idx + 6] += dL_dT3.x;
	dL_dtransMats[9 * idx + 7] += dL_dT3.y;
	dL_dtransMats[9 * idx + 8] += dL_dT3.z;

	// just use to hack the projected 2D gradient here.
	float z = transMat[8];
	dL_dmean2Ds[idx].x = dL_dtransMats[9 * idx + 2] * z * W; // to ndc 
	dL_dmean2Ds[idx].y = dL_dtransMats[9 * idx + 5] * z * H; // to ndc
}


void BACKWARD::preprocess(
	int P, int D, int M,
	const float3* means3D,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec2* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* transMats,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy, const float pp_shifty,
	const glm::vec3* campos, 
	float3* dL_dmean2Ds,
	const float* dL_dnormal3Ds,
	float* dL_dtransMats,
	float* dL_dcolors,
	float* dL_dshs,
	glm::vec3* dL_dmean3Ds,
	glm::vec2* dL_dscales,
	glm::vec4* dL_drots,
	float* shs_rest,
	float* dL_dshs_rest,
	const ShAdamArgs* sh_adam)
{
	// Propagate gradients for the path of 2D conic matrix computation.
	// Somewhat long, thus it is its own kernel rather than being part of 
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.	
	// propagate gradients to transMat

	// ★ 2026-11-21 反單應交點：先把 render 存的 dL/dp' 累加量換回 dL/dT（必須在 computeAABB 之前：它會加上 mean2D 那條路並回寫 dL_dmean2D）
	if (s_aih_conv != nullptr) {
		aihToTransGradCUDA << <(P + 255) / 256, 256 >> > (P, radii, s_aih_conv, dL_dtransMats, s_aih_hom);
		s_aih_conv = nullptr;
	}
	// we do not use the center actually
	float W = focal_x * tan_fovx;
	float H = focal_y * tan_fovy;
	computeAABB << <(P + 255) / 256, 256 >> >(
		P,
		radii,
		W, H,
		transMats,
		dL_dmean2Ds,
		dL_dtransMats);
	
	// propagate gradients from transMat to mean3d, scale, rot, sh, color
	// ★ 2026-10-24 SH 分開存放／Adam 融進 backward（sh_adam.h）
	if (shs_rest != nullptr && sh_adam != nullptr) {
		// 驗證模式：dL_dshs／dL_dshs_rest 非 nullptr => 也寫出用到的 SH 梯度
#define SHA_ARGS P, D, M, (float3*)means3D, transMats, radii, (float*)shs, shs_rest, clamped, (glm::vec2*)scales, (glm::vec4*)rotations, \
			viewmatrix, focal_x, focal_y, tan_fovx, tan_fovy, pp_shifty, campos, dL_dtransMats, dL_dnormal3Ds, dL_dcolors, \
			dL_dmean3Ds, dL_dscales, dL_drots, dL_dshs, dL_dshs_rest, *sh_adam
		if (s_shK_b > 0)   // ★ 11-21 晚 SH 可觀測子空間基底
			preprocessShAdamCUDA<NUM_CHANNELS, true><< <(P + SHA_T - 1) / SHA_T, SHA_T >> >(SHA_ARGS);
		else
			preprocessShAdamCUDA<NUM_CHANNELS><< <(P + SHA_T - 1) / SHA_T, SHA_T >> >(SHA_ARGS);
#undef SHA_ARGS
		return;
	}
	if (shs_rest != nullptr) {
#define SHP_ARGS P, D, M, (float3*)means3D, transMats, radii, shs, clamped, \
			(glm::vec2*)scales, (glm::vec4*)rotations, scale_modifier, viewmatrix, projmatrix, focal_x, focal_y, tan_fovx, tan_fovy, \
			pp_shifty, campos, dL_dtransMats, dL_dnormal3Ds, dL_dcolors, dL_dshs, dL_dmean3Ds, dL_dscales, dL_drots, shs_rest, dL_dshs_rest
		if (s_shK_b > 0)   // ★ 11-21 晚 SH 可觀測子空間基底
			preprocessCUDA<NUM_CHANNELS, 2><< <(P + 255) / 256, 256 >> >(SHP_ARGS);
		else
			preprocessCUDA<NUM_CHANNELS, 1><< <(P + 255) / 256, 256 >> >(SHP_ARGS);
#undef SHP_ARGS
		return;
	}
	preprocessCUDA<NUM_CHANNELS, 0><< <(P + 255) / 256, 256 >> > (
		P, D, M,
		(float3*)means3D,
		transMats,
		radii,
		shs,
		clamped,
		(glm::vec2*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		viewmatrix,
		projmatrix,
		focal_x, 
		focal_y,
		tan_fovx,
		tan_fovy,
		pp_shifty,
		campos,	
		dL_dtransMats,
		dL_dnormal3Ds,
		dL_dcolors,
		dL_dshs,
		dL_dmean3Ds,
		dL_dscales,
		dL_drots,
		nullptr,
		nullptr
	);
}

void BACKWARD::setDepthCap(const float* cap_inv, int n)
{
	cudaMemcpyToSymbol(g_cap_inv_b, &cap_inv, sizeof(const float*));
	cudaMemcpyToSymbol(g_cap_n_b, &n, sizeof(int));
}

// ★ 2026-11-13 規格 3 §4-3：B 的梯度模式（0＝現狀、3＝只補前面）
void BACKWARD::setRemovalAcc(float* racc)
{
	cudaMemcpyToSymbol(g_racc_b, &racc, sizeof(float*));
	s_rac_on_b = (racc != nullptr);
}

void BACKWARD::setSurfThick(const float* thk, float* dthk, const float* ext)
{
	const float4* t = reinterpret_cast<const float4*>(thk);
	float4* d = reinterpret_cast<float4*>(dthk);
	const float2* e = reinterpret_cast<const float2*>(ext);
	cudaMemcpyToSymbol(g_thk_b, &t, sizeof(const float4*));
	cudaMemcpyToSymbol(g_dthk_b, &d, sizeof(float4*));
	cudaMemcpyToSymbol(g_thk_ext_b, &e, sizeof(const float2*));
	s_thk_on_b = (thk != nullptr);
}

void BACKWARD::setSurfTex(const float* tex, float* dtex)
{
	const float2* t = reinterpret_cast<const float2*>(tex);
	float2* d = reinterpret_cast<float2*>(dtex);
	cudaMemcpyToSymbol(g_tex_b, &t, sizeof(const float2*));
	cudaMemcpyToSymbol(g_dtex_b, &d, sizeof(float2*));
	s_tex_on_b = (tex != nullptr);
}

void BACKWARD::setDepthCapGradMode(int mode)
{
	cudaMemcpyToSymbol(g_cap_grad_mode_b, &mode, sizeof(int));
}

void BACKWARD::setSkipFlags(int f)
{
	static int cur = -1;
	if (f != cur) { cudaMemcpyToSymbol(g_skipf_b, &f, sizeof(int)); cur = f; }
}

void BACKWARD::setSatGrad(bool on)
{
	static int cur = -1;
	const int v = on ? 1 : 0;
	if (v != cur) { const bool b = on; cudaMemcpyToSymbol(g_sat_grad_b, &b, sizeof(bool)); cur = v; }
}

void BACKWARD::setBwdWMin(float w)   // ★ 12-06 反向截斷門檻（0＝關）
{
	static float cur = -1.f;
	if (w != cur) { cudaMemcpyToSymbol(g_bwd_wmin_b, &w, sizeof(float)); cur = w; }
}

void BACKWARD::setAlphaMax(float a)
{
	static float cur = -1.f;
	if (a != cur) { cudaMemcpyToSymbol(g_alpha_max_b, &a, sizeof(float)); cur = a; }
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float* bg_color,
	const float2* means2D,
	const float4* normal_opacity,
	const float* colors,
	const float* transMats,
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
	int flags,
	const uint8_t* pair_used,
	const float* aih)
{
	// flags：bit0 = geom（幾何梯度）、bit1 = 關掉 absgrad（舊呼叫端傳 true/false => bit1=0 => absgrad 照舊開）
	const bool geom = (flags & 1) != 0;
	const bool absg = (flags & 2) == 0;
	const bool sat = (flags & 4) != 0;
	const bool red = (flags & 8) != 0;
	const bool pbit = (flags & 16) != 0 && pair_used != nullptr;   // ★ 2026-10-16 配對貢獻 bit
	const bool dst = (flags & 32) != 0;                              // ★ 2026-10-19 dist 版 lean（只在 geom 關時；forward 要是 MODE 5）
	const bool zskip = (flags & 64) != 0;                            // ★ 2026-11-05 上游梯度全 0 的像素不處理（只在 renderCUDA_opt）
	// ★ 2026-11-21 反單應交點只在 renderCUDA_opt 的非 DST 實例；其他路徑一律原寫法、也不換算
	s_aih_conv = ((flags & 1024) && aih != nullptr && !geom && !dst && (sat || red || pbit || zskip)) ? aih : nullptr;
	s_aih_hom = (s_aih_conv != nullptr) && (flags & 4096);   // ★ 11-21 晚 #9（kernel 內看 g_skipf_b & 32，兩者都由 geom_grad bit 4096 來）
	const float* xc_ptr = (flags & 2048) ? aih : nullptr;   // ★ 11-21 幾何配對遮罩（只給 renderCUDA；opt 路徑有配對位元）
	if (!geom && (sat || red || pbit || dst || zskip)) {
#define OPT_ARGS ranges, point_list, W, H, bg_color, means2D, normal_opacity, transMats, colors, final_Ts, n_contrib, dL_dpixels, dL_dtransMat, dL_dmean2D, dL_dopacity, dL_dcolors, (pbit ? pair_used : nullptr), (dst ? dL_depths : nullptr), zskip, s_aih_conv
#define OPT_L(A, S, R, D) do { if (s_tex_on_b) renderCUDA_opt<NUM_CHANNELS, A, S, R, D, true, false, false> << <grid, block >> >(OPT_ARGS); \
                              else if (s_thk_on_b && s_rac_on_b) renderCUDA_opt<NUM_CHANNELS, A, S, R, D, false, true, true> << <grid, block >> >(OPT_ARGS); \
                              else if (s_thk_on_b) renderCUDA_opt<NUM_CHANNELS, A, S, R, D, false, true, false> << <grid, block >> >(OPT_ARGS); \
                              else if (s_rac_on_b) renderCUDA_opt<NUM_CHANNELS, A, S, R, D, false, false, true> << <grid, block >> >(OPT_ARGS); \
                              else renderCUDA_opt<NUM_CHANNELS, A, S, R, D, false, false, false> << <grid, block >> >(OPT_ARGS); } while (0)
#define OPT_SR(A, D) { if (sat && red) OPT_L(A, true, true, D); else if (sat) OPT_L(A, true, false, D); else if (red) OPT_L(A, false, true, D); else OPT_L(A, false, false, D); }
		if (dst) { if (absg) OPT_SR(true, true) else OPT_SR(false, true) }
		else     { if (absg) OPT_SR(true, false) else OPT_SR(false, false) }
#undef OPT_SR
#undef OPT_L
#undef OPT_ARGS
		return;
	}
#define RCUDA_ARGS ranges, point_list, W, H, focal_x, focal_y, bg_color, means2D, normal_opacity, transMats, colors, depths, final_Ts, n_contrib, dL_dpixels, dL_depths, dL_dtransMat, dL_dmean2D, dL_dnormal3D, dL_dopacity, dL_dcolors, xc_ptr
	if (!geom) {
		if (absg) renderCUDA<NUM_CHANNELS, false, true> << <grid, block >> >(RCUDA_ARGS);
		else renderCUDA<NUM_CHANNELS, false, false> << <grid, block >> >(RCUDA_ARGS);
		return;
	}
	if (!absg) {
		renderCUDA<NUM_CHANNELS, true, false> << <grid, block >> >(RCUDA_ARGS);
		return;
	}
#undef RCUDA_ARGS
	renderCUDA<NUM_CHANNELS, true, true> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		bg_color,
		means2D,
		normal_opacity,
		transMats,
		colors,
		depths,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_depths,
		dL_dtransMat,
		dL_dmean2D,
		dL_dnormal3D,
		dL_dopacity,
		dL_dcolors,
		xc_ptr
		);
}
