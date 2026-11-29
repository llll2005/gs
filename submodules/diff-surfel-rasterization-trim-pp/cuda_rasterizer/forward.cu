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

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

// ★ 2026-11-07 record 模式（record_transmittance）累加逐顆 Σ T（到達該顆時的穿透率）而不是 Σ T*alpha
//   （使用者 11-07「1 作看看」：逐顆可見度——躲在表面後面＝T 小；斜看的立面＝T 大但每像素 alpha 小，T*alpha 分不開兩者）。
//   lean bit 256（rasterizer_impl.cu 每次 forward 前設定）；0＝原行為。只影響 record pass（MODE 0+record／2／4），訓練中累加（rec_acc／WACC）不動。
__device__ int g_record_T = 0;
// ★ 2026-11-07 alpha 上限（使用者 11-07「能讓 alpha 最大值＝1 嗎」）：原本 min(0.99, o·G) => 一層不透明面元後 T＝0.01，
//   下一層不透明的 test_T＝0.01×0.01＝1e-4 剛好沒小於飽和門檻 => 被混合、拿 1% 貢獻與梯度（地底／建築內部被一直調的原因）。
//   0.999（gsplat 的值）=> 一層後 T＝1e-3，下一層 α >= 0.9 的 test_T <= 1e-4 => 像素停止、後面的完全不被算到（C＝0、零梯度）。
//   不能真的設 1：backward 用 T／(1−α) 往回推。lean bit 512（rasterizer_impl.cu 每次 forward 前設定）；預設 0.99＝原行為。
__device__ float g_alpha_max = 0.99f;
// ★ 2026-11-08 飽和門檻（使用者「減少 tile／每像素工作量」）：像素在 test_T < g_t_sat 時停止；預設 1e-4＝原行為（逐位元相同）。
//   lean bit 1024 => 1e-3（忽略的顏色 <= 0.1%，不到 8 位元色階半格）。backward 跟著 forward 的最後貢獻者走，不用改。
__device__ float g_t_sat = 0.0001f;
// ★ 2026-11-29 alpha 上限 1（使用者「我要的是 1 不是 0.999，把會出問題的部分改掉」；lean bit 262144）：
//   問題 1：原本 test_T < g_t_sat 的那一顆「不混合就停」=> α≈1 的面元整顆被丟掉（像素停在它前面）。
//     => g_incl_last：這一顆照樣混合、更新 T，然後才停（它是最後貢獻者，backward 從它開始往回走）。
//   問題 2：backward 用 T／(1−α) 往回推 => α 不能真的等於 1。上限設 1−1e-6（0.999999f；1−α 在 float 精確，T_final＝T·(1−α) 可以準確反推；
//     背景漏光 1e-6，畫面上等於 1）。只會是最後貢獻者的 α 接近 1，所以只有它的反推要除 1e-6 級的數，之前的都正常。
//   關閉時 g_incl_last＝false、上限照舊 => 逐位元同原行為。
__device__ bool g_incl_last = false;
__device__ int g_skipf = 0;   // ★ 2026-11-16 A-1／A-3（見 FORWARD::setSkipFlags）
// ★ 2026-11-11 逐像素深度上限圖（auxiliary.h CAP_OFFSET）：g_cap_n＝圖的像素數（要等於 W*H 才用；0＝沒設）。
//   呼叫端（Python 的 autograd Function）只在那一次 forward／backward 前後設定與清掉 => 其他渲染（驗證、trim record）不受影響。
__device__ const float* g_cap_inv = nullptr;
__device__ int g_cap_n = 0;
// ★ 2026-11-11 逐顆「出的力有多少落在上限後面」（只在上限圖有設的像素、MODE 0 完整路徑）：g_cacc_tot[i] += T·α、
//   且這份貢獻的交點深度 > 上限時 g_cacc_bh[i] += T·α。被擋住的顆粒 T≈0 自然沒有份量；深度用的是光線與面元的交點（同 capB）。
//   nullptr＝不累加（預設；渲染與所有輸出通道逐位元不變）。呼叫端只在那一次 forward 前後設定與清掉。
__device__ float* g_cacc_bh = nullptr;
__device__ float* g_cacc_tot = nullptr;
// ★ 2026-11-28 面內亮度漸變（使用者「面元記主要顏色＋漸變範式」）：每顆 2 個數 g，像素顏色＝顏色 x max(0, 1 + g·s)，
//   s＝光線與面元交點的局部座標（以尺度為單位；只在 ray-splat 分支，濾波分支 f＝1）。nullptr＝原寫法（逐位元相同）。
//   呼叫端（Python autograd Function）只在那一次 forward／backward 前後設定與清掉（同 g_cap_inv）。
__device__ const float2* g_tex = nullptr;
// ★ 2026-11-29 固定厚度（訓練版；auxiliary.h thickRho）：g_thk＝每顆 (Cu, Cv, Cw, s_w)；g_thk_ext＝preprocess 寫的螢幕外擴 (dx, dy) px
//   （精確盒、幾何配對遮罩、binning 盒都要加上，否則斜看時變寬的部分被剪掉）。nullptr＝原寫法。
__device__ const float4* g_thk = nullptr;
__device__ float2* g_thk_ext = nullptr;
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for
	// "Differentiable Point-Based Radiance Fields for
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// ★ 2026-10-24 SH 分開存放：sh[0] 從 shs_dc 讀、sh[1..] 從 shs_rest 讀；算式與 computeColorFromSH 逐字相同（只換係數來源）。
//   原函式一字不動 => 沒開的路徑 codegen 不受影響。
__device__ glm::vec3 computeColorFromSHSplit(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos,
	const float* shs_dc, const float* shs_rest, bool* clamped)
{
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	const glm::vec3* rr = ((const glm::vec3*)shs_rest) + idx * (max_coeffs - 1);
#define SHK(k) rr[(k) - 1]
	glm::vec3 result = SH_C0 * ((const glm::vec3*)shs_dc)[idx];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * SHK(1) + SH_C1 * z * SHK(2) - SH_C1 * x * SHK(3);

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * SHK(4) +
				SH_C2[1] * yz * SHK(5) +
				SH_C2[2] * (2.0f * zz - xx - yy) * SHK(6) +
				SH_C2[3] * xz * SHK(7) +
				SH_C2[4] * (xx - yy) * SHK(8);

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * SHK(9) +
					SH_C3[1] * xy * z * SHK(10) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * SHK(11) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * SHK(12) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * SHK(13) +
					SH_C3[5] * z * (xx - yy) * SHK(14) +
					SH_C3[6] * x * (xx - 3.0f * yy) * SHK(15);
			}
		}
	}
#undef SHK
	result += 0.5f;

	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// ★ 2026-11-21 晚 SH 可觀測子空間基底（紀錄/實驗分析/40）：高階 SH 只存 K 個係數 a（每色版），rest_l = Σ_j U[l][j] a_j（l = 0..14）。
//   U 放常數記憶體（列距 15）；K = 0 = 關（不會走到這裡：只有 BASIS 模板實例才呼叫）。算式其餘與 computeColorFromSHSplit 逐字相同。
__constant__ float c_shU_f[225];
__constant__ int c_shK_f;
static int s_shK_f = 0;
// ★ 2026-11-29 白色秩 1（使用者「sh白 可以改光柵器」）：shs_rest 存 [P, K, 1]（每顆 K 個係數、三個色版共用＝無彩），
//   展開時 a_j 廣播成 (a_j, a_j, a_j)；backward 把三個色版的梯度加總成一個。只在基底模式用；0＝原本每色版各 K 個。
__constant__ int c_shW_f;
void FORWARD::setShWhite(bool w) { const int v = w ? 1 : 0; static int cur = -1; if (v != cur) { cudaMemcpyToSymbol(c_shW_f, &v, sizeof(int)); cur = v; } }
void FORWARD::setShBasis(const float* U, int K)
{
	if (K > 0) cudaMemcpyToSymbol(c_shU_f, U, sizeof(float) * 225);
	cudaMemcpyToSymbol(c_shK_f, &K, sizeof(int));
	s_shK_f = K;
}
__device__ glm::vec3 computeColorFromSHBasis(int idx, int deg, const glm::vec3* means, glm::vec3 campos,
	const float* shs_dc, const float* shs_rest, bool* clamped)
{
	const int K = c_shK_f;
	glm::vec3 av[15];
	if (c_shW_f) {   // ★ 11-29 白色秩 1：每顆 K 個係數、三個色版共用
		const float* aw = shs_rest + idx * K;
		for (int j = 0; j < K; j++) av[j] = glm::vec3(aw[j]);
	} else {
		const glm::vec3* aa = ((const glm::vec3*)shs_rest) + idx * K;
		for (int j = 0; j < K; j++) av[j] = aa[j];
	}
	glm::vec3 rr[15];
	for (int l = 0; l < 15; l++) {
		glm::vec3 acc(0.f);
		for (int j = 0; j < K; j++) acc += c_shU_f[l * 15 + j] * av[j];
		rr[l] = acc;
	}
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);
#define SHK(k) rr[(k) - 1]
	glm::vec3 result = SH_C0 * ((const glm::vec3*)shs_dc)[idx];
	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * SHK(1) + SH_C1 * z * SHK(2) - SH_C1 * x * SHK(3);
		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * SHK(4) +
				SH_C2[1] * yz * SHK(5) +
				SH_C2[2] * (2.0f * zz - xx - yy) * SHK(6) +
				SH_C2[3] * xz * SHK(7) +
				SH_C2[4] * (xx - yy) * SHK(8);
			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * SHK(9) +
					SH_C3[1] * xy * z * SHK(10) +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * SHK(11) +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * SHK(12) +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * SHK(13) +
					SH_C3[5] * z * (xx - yy) * SHK(14) +
					SH_C3[6] * x * (xx - 3.0f * yy) * SHK(15);
			}
		}
	}
#undef SHK
	result += 0.5f;
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Compute a 2D-to-2D mapping matrix from a tangent plane into a image plane
// given a 2D gaussian parameters.
__device__ bool computeTransMat(const glm::vec3 &p_world, const glm::vec4 &quat, const glm::vec2 &scale, const float *viewmat, const float4 &intrins, float tan_fovx, float tan_fovy, float* transMat, float3 &normal) {
	// Setup cameras
	// Currently only support ideal pinhole camera
	// but more advanced intrins can be implemented
	const glm::mat3 W = glm::mat3(
		viewmat[0],viewmat[1],viewmat[2],
		viewmat[4],viewmat[5],viewmat[6],
		viewmat[8],viewmat[9],viewmat[10]
	);
	const glm::vec3 cam_pos = glm::vec3(viewmat[12], viewmat[13], viewmat[14]); // camera center
	const glm::mat4 P = glm::mat4(
		intrins.x, 0.0, 0.0, 0.0,
		0.0, intrins.y, 0.0, 0.0,
		intrins.z, intrins.w, 1.0, 1.0,
		0.0, 0.0, 0.0, 0.0
	);

	// Make the geometry of 2D Gaussian as a Homogeneous transformation matrix
	// under the camera view, See Eq. (5) in 2DGS' paper.
	glm::vec3 p_view = W * p_world + cam_pos;
	glm::mat3 R = quat_to_rotmat(quat) * scale_to_mat({scale.x, scale.y, 1.0f}, 1.0f);
	glm::mat3 M = glm::mat3(W * R[0], W * R[1], p_view);
	glm::vec3 tn = W*R[2];
	float cos = glm::dot(-tn, p_view);

#if BACKFACE_CULL
	if (cos == 0.0f) return false;
#endif

#if RENDER_AXUTILITY and DUAL_VISIABLE
	// This means a 2D Gaussian is dual visiable.
	// Experimentally, turning off the dual visiable works eqully.
	float multiplier = cos > 0 ? 1 : -1;
	tn *= multiplier;
#endif
	// projection into screen space, see Eq. (7)
	glm::mat4x3 T = glm::transpose(P * glm::mat3x4(
		glm::vec4(M[0], 0.0),
		glm::vec4(M[1], 0.0),
		glm::vec4(M[2], 1.0)
	));

	transMat[0] = T[0].x;
	transMat[1] = T[0].y;
	transMat[2] = T[0].z;
	transMat[3] = T[1].x;
	transMat[4] = T[1].y;
	transMat[5] = T[1].z;
	transMat[6] = T[2].x;
	transMat[7] = T[2].y;
	transMat[8] = T[2].z;
	normal = {tn.x, tn.y, tn.z};
	return true;
}

// Computing the bounding box of the 2D Gaussian and its center,
// where the center of the bounding box is used to create a low pass filter
// in the image plane
// 精確圓錐外接盒（2026-09-20）。computeAABB 算的是 **r=1** 那條等高線的精確外接盒，呼叫端再乘
// truncated_R —— 那是**線性化**：ray-splat 交點 p = k x l 對像素是仿射的（因為 Tw x Tw = 0），
// 所以 u^2 + v^2 <= R^2 在螢幕上是真正的圓錐曲線，而不同 R 的等高線在透視下**不是等比放大**。
// 精確解同成本：把對偶簽名 (1,1,-1) 換成 (R^2, R^2, -1)。正交極限下自動退化回 R * extent(1)。
//
// ⚠⚠ 這裡回傳的 center 是**該層的**中心，會隨 R 移動，**絕對不可以**寫進 points_xy_image：
//    那個值同時是 renderCUDA 低通核 rho2d 的中心、以及 backward.cu computeAABB 梯度回傳的依據
//    （兩者都按 r=1 的公式）。呼叫端要拿原本的 r=1 中心配上這裡的 [center +- extent] 組不對稱盒。
// ⚠ d = C*_33 ~= -(深度^2)，**負號是常態**；中心與半寬都是 C* 的比值，對整體符號不變
//   => 只有 d == 0 才是真退化（與原版同判準）。
__device__ bool computeAABB_R(const float *transMat, const float R, float2 & center, float2 & extent)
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

	glm::vec3 p = glm::vec3(
		glm::dot(f, T[0] * T[3]),
		glm::dot(f, T[1] * T[3]),
		glm::dot(f, T[2] * T[3]));

	glm::vec3 h0 = p * p -
		glm::vec3(
			glm::dot(f, T[0] * T[0]),
			glm::dot(f, T[1] * T[1]),
			glm::dot(f, T[2] * T[2])
		);

	glm::vec3 h = sqrt(max(glm::vec3(0.0), h0));
	center = {p.x, p.y};
	extent = {h.x, h.y};
	return true;
}

__device__ bool computeAABB(const float *transMat, float2 & center, float2 & extent, int W, int H) {
	glm::mat4x3 T = glm::mat4x3(
		transMat[0], transMat[1], transMat[2],
		transMat[3], transMat[4], transMat[5],
		transMat[6], transMat[7], transMat[8],
		transMat[6], transMat[7], transMat[8]
	);

	float d = glm::dot(glm::vec3(1.0, 1.0, -1.0), T[3] * T[3]);

	if (d == 0.0f) return false;

	glm::vec3 f = glm::vec3(1.0, 1.0, -1.0) * (1.0f / d);

	glm::vec3 p = glm::vec3(
		glm::dot(f, T[0] * T[3]),
		glm::dot(f, T[1] * T[3]),
		glm::dot(f, T[2] * T[3]));
	
	if (p.x < -W/4 || p.x > W*5/4 || p.y < -H/4 || p.y > H*5/4)
		return false;

	glm::vec3 h0 = p * p -
		glm::vec3(
			glm::dot(f, T[0] * T[0]),
			glm::dot(f, T[1] * T[1]),
			glm::dot(f, T[2] * T[2])
		);

	glm::vec3 h = sqrt(max(glm::vec3(0.0), h0)) + glm::vec3(0.0, 0.0, 1e-2);
	center = {p.x, p.y};
	extent = {h.x, h.y};
	return true;
}

// Perform initial steps for each Gaussian prior to rasterization.
// ★ 2026-11-21 反單應交點（純數學化簡 #1；紀錄/實驗分析/39）。transMat 的三列 Tu, Tv, Tw 滿足 Tu·h = xZ、Tv·h = yZ、Tw·h = Z（h = (u,v,1)），
//   即 M = K C，K = [[fx,0,cx],[0,fy,cy],[0,0,1]]、C = [s0 t0, s1 t1, mu]（相機座標的兩個切向量與中心）。
//   => h / Z = M^{-1} (x, y, 1) = C^{-1} K^{-1} (x, y, 1)；C^{-1} 的三列有閉式（單位向量外積，沒有相消）：
//        r0 = (t1 x mu) / (s0 n·mu)、r1 = (mu x t0) / (s1 n·mu)、r2 = n / (n·mu)，n = t0 x t1
//   錨定在中心投影 (x_mu, y_mu)（M^{-1}(x_mu, y_mu, 1) = (0, 0, 1/Z_c)）以避免逐像素求值的相消：
//        p' = (0, 0, 1/Z_c) + (x - x_mu) q0 + (y - y_mu) q1，q0 = (r0.x, r1.x, r2.x)/fx、q1 = (r0.y, r1.y, r2.y)/fy
//   輸出 aih[9i..9i+8] = q0, q1, x_mu, y_mu, 1/Z_c（只對 radii > 0 的顆粒；其餘不讀）。CPU 驗證：tools/probe/invhomog_verify_1121.py
__device__ __forceinline__ void aihFromGeom(const glm::vec3 p_world, const glm::vec4 quat, const glm::vec2 s,
	const float* viewmat, const float fx, const float fy, const float cx, const float cy, float* A)
{
	const glm::mat3 W = glm::mat3(
		viewmat[0], viewmat[1], viewmat[2],
		viewmat[4], viewmat[5], viewmat[6],
		viewmat[8], viewmat[9], viewmat[10]);
	const glm::vec3 cam_pos = glm::vec3(viewmat[12], viewmat[13], viewmat[14]);
	const glm::vec3 mu = W * p_world + cam_pos;
	const glm::mat3 R = quat_to_rotmat(quat);                 // 同 computeTransMat（含正規化）
	const glm::vec3 t0 = W * R[0], t1 = W * R[1];
	const glm::vec3 n = glm::cross(t0, t1);
	float nm = glm::dot(n, mu);
	if (fabsf(nm) < 1e-30f) nm = (nm < 0.f) ? -1e-30f : 1e-30f;   // 相機恰在面元平面上（側對）：與原寫法一樣交給低通濾波分支
	const float inm = 1.0f / nm;
	const glm::vec3 r0 = glm::cross(t1, mu) * (inm / s.x);
	const glm::vec3 r1 = glm::cross(mu, t0) * (inm / s.y);
	const glm::vec3 r2 = n * inm;
	const float ifx = 1.0f / fx, ify = 1.0f / fy, iz = 1.0f / mu.z;
	A[0] = r0.x * ifx; A[1] = r1.x * ifx; A[2] = r2.x * ifx;
	A[3] = r0.y * ify; A[4] = r1.y * ify; A[5] = r2.y * ify;
	A[6] = fx * mu.x * iz + cx; A[7] = fy * mu.y * iz + cy; A[8] = iz;
}

__global__ void computeAIHCUDA(int P, const float* orig_points, const glm::vec2* scales, const glm::vec4* rotations,
	const float* viewmat, const float fx, const float fy, const float cx, const float cy, const int* radii, float* aih)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0)) return;
	aihFromGeom(glm::vec3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]), rotations[idx], scales[idx],
		viewmat, fx, fy, cx, cy, aih + 9 * idx);
}

void FORWARD::computeAIH(int P, const float* means3D, const glm::vec2* scales, const glm::vec4* rotations,
	const float* viewmatrix, const float focal_x, const float focal_y, const int W, const int H, const float pp_shifty,
	const int* radii, float* aih)
{
	computeAIHCUDA << <(P + 255) / 256, 256 >> > (P, means3D, scales, rotations, viewmatrix,
		focal_x, focal_y, float(W) / 2.0f, float(H) / 2.0f + pp_shifty, radii, aih);
}

// ★ 2026-10-24 SPLIT（模板參數）：SH 分開存放，shs＝dc、shs_rest＝其餘係數。SPLIT=false 時與原 kernel 相同。
template<int C, bool SPLIT, bool BASIS = false>   // ★ 11-21 晚 BASIS：高階 SH 走可觀測子空間基底（需 SPLIT）
__global__ void preprocessCUDA(int P, int D, int M,
	const float* orig_points,
	const glm::vec2* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	bool* clamped,
	const float* transMat_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	const float tan_fovx, const float tan_fovy, const float pp_shifty,
	const float focal_x, const float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* transMats,
	float* rgb,
	float4* normal_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	ushort4* rects,
	bool exact_conic_aabb,
	bool prefiltered,
	const float* shs_rest,
	float* aih)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	glm::vec3 p_world = glm::vec3(orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2]);
	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	float4 intrins = {focal_x, focal_y, float(W)/2.0, float(H)/2.0 + pp_shifty};
	glm::vec2 scale = scales[idx];
	glm::vec4 quat = rotations[idx];

	const float* transMat;
	bool ok;
	float3 normal;
	if (transMat_precomp != nullptr)
	{
		transMat = transMat_precomp + idx * 9;
	}
	else
	{
		ok = computeTransMat(p_world, quat, scale, viewmatrix, intrins, tan_fovx, tan_fovy, transMats + idx * 9, normal);
		if (!ok) return;
		transMat = transMats + idx * 9;
	}

	//  compute center and extent
	float2 center;
	float2 extent;
	ok = computeAABB(transMat, center, extent, W, H);
	if (!ok) return;

	// add the bounding of countour
#if EXACT_SUPPORT
	// Exact alpha-support bound (2026-07-28). The blend loop already discards any sample with
	// alpha < 1/255 in BOTH passes (forward.cu `if (alpha < 1.0f/255.0f) continue;` and the
	// mirror in backward.cu), so a tile in which this Gaussian's PEAK alpha stays under that
	// threshold contributes exactly nothing to the image and nothing to any gradient -- yet we
	// still allocate a binning entry for it. Solving for where the falloff crosses the
	// threshold gives the radius beyond which the primitive is provably invisible:
	//
	//     alpha = o * exp(-rho/2) >= 1/255   <=>   rho <= 2*ln(255*o)
	//
	// so truncated_R = sqrt(2*ln(255*o)), and any Gaussian with o <= 1/255 never reaches the
	// threshold anywhere and can be dropped from binning outright. The `max(extent, FilterSize)`
	// below already covers the low-pass disc, since the shader takes rho = min(rho3d, rho2d):
	// the support is the UNION of the ellipse and a screen disc of radius FilterSize*sqrt(rho),
	// and both scale with the same truncated_R.
	//
	// NOTE the min() against 3.f. TIGHTBBOX is `#define`d to 0 in auxiliary.h, so the build we
	// actually ship uses a flat 3-sigma box for every primitive regardless of opacity; that, not
	// the TIGHTBBOX formula, is the baseline to stay under. The exact radius EXCEEDS 3 for
	// o > exp(-2.0785) ~= 0.125 (at o=1 it is 3.33, i.e. the flat 3-sigma cut currently discards
	// contribution still worth 2.8/255), so lifting the cap would change output for the better
	// rather than leave it identical. Capping at 3 keeps this a pure, provable memory/speed win
	// with byte-identical renders, which is the thing to measure first; set EXACT_SUPPORT_GROW
	// to lift it and measure the quality side as a separate experiment.
	//
	// Cf. StopThePop (SIGGRAPH 2024) Sec 3.4, which performs the same rejection per tile via an
	// argmax within each tile; this closed form needs no per-tile work. Measured on b12@30k:
	// 58.5% of points fall below 1/255 outright and tile intersections drop ~4.3x, which is the
	// dominant term of the VRAM budget. See 紀錄/論文核對表.md §11.
	if (opacities[idx] <= 1.0f / 255.0f)
		return;
#if EXACT_SUPPORT_RADIUS
	float truncated_R = sqrtf(max(2.f * logf(255.f * opacities[idx]), 0.000001));
#if !EXACT_SUPPORT_GROW
	truncated_R = min(truncated_R, 3.f);
#endif
#else
	float truncated_R = 3.f;      // isolation build: drop-only, radius untouched
#endif
#elif TIGHTBBOX // no use in the paper, but it indeed help speeds.
	// the effective extent is now depended on the opacity of gaussian.
	float truncated_R = sqrtf(max(9.f + logf(opacities[idx]), 0.000001));
#else
	float truncated_R = 3.f;
#endif
	float radius = ceil(truncated_R * max(max(extent.x, extent.y), FILTER_SIZE_C));
#if EXACT_SUPPORT
	// The exact-support radius is a TIGHT bound, so float error in logf plus the ceil() can
	// drop samples sitting exactly on the alpha = 1/255 boundary. Measured without this margin:
	// renders differed by at most 1.5e-3 (0.38 of an 8-bit level) but across up to 25% of
	// pixels -- many marginal samples, not a few large errors. One extra pixel of slack costs
	// at most one ring of tiles and buys back exactness.
	radius += EXACT_SUPPORT_MARGIN_PX;
#if !EXACT_SUPPORT_GROW
	// GROW=0 的語意是「只縮不長」：margin 與浮點誤差都不得讓半徑超過原本的平坦 3-sigma 盒，
	// 否則會在另一個方向上改變輸出（高不透明度顆粒的 truncated_R 已被 cap 在 3）。
	radius = min(radius, ceil(3.f * max(max(extent.x, extent.y), FILTER_SIZE_C)));
#endif
#endif

	uint2 rect_min, rect_max;
	// ★ 2026-11-29 固定厚度：中心沿法向 ±R·s_w 兩端點投到螢幕的位移（＋1 px）＝盒子要外擴的量（R＝truncated_R）
	float th_dx = 0.f, th_dy = 0.f;
	if (g_thk != nullptr && transMat_precomp == nullptr) {
		const float sw = g_thk[idx].w;
		if (sw > 0.f) {
			const float x0 = intrins.x * p_view.x / p_view.z + intrins.z, y0 = intrins.y * p_view.y / p_view.z + intrins.w;
			for (int sg = -1; sg <= 1; sg += 2) {
				const float h = sg * truncated_R * sw;
				const float qx = p_view.x + h * normal.x, qy = p_view.y + h * normal.y, qz = p_view.z + h * normal.z;
				if (qz <= 0.01f) { th_dx = th_dy = 1e4f; continue; }
				th_dx = fmaxf(th_dx, fabsf(intrins.x * qx / qz + intrins.z - x0));
				th_dy = fmaxf(th_dy, fabsf(intrins.y * qy / qz + intrins.w - y0));
			}
			// ★ 11-29 開銷：原本一律 +1 px（大多數面元 1～3 px => 配對大增）；投影位移 < 0.5 px 的當 0（原本的盒子已有 1 px 餘量、遮罩的 tau 放寬過）
			if (th_dx < 0.5f && th_dy < 0.5f) { th_dx = 0.f; th_dy = 0.f; }
			else { th_dx = fminf(th_dx, 1e4f); th_dy = fminf(th_dy, 1e4f); }
		}
		g_thk_ext[idx] = make_float2(th_dx, th_dy);
	}
	// ⚠⚠ 2026-09-21 量到的一般性事實：**在這個 kernel 裡多加程式碼會擾動基準路徑**。
	//   把本分支 `if (false)` 讓編譯器消掉，渲染就精確回到 SHA a13583c9b550e9a2；
	//   留著（即使執行期為 false）就變成 97a14a2de65e4793，最大差 1.8/255、5.9% 像素。
	//   機制：codegen（暫存器配置／浮點收縮）變了，而 `ceil()` 把 sub-ULP 放大成 ±1px 的
	//   半徑，進而改變 tile 歸屬。平均差 9.0e-08 => 對 PSNR 的影響遠小於 0.001 dB。
	//   ⇒ **跨建置不可宣稱逐位元相同**；單變數 A/B 必須兩臂用同一個 .so、自帶對照，不可引用舊數字。
	if (exact_conic_aabb)
	{
	// ★ 精確圓錐盒（不對稱）。`center`（r=1 的中心）完全不動 => renderCUDA 的低通核 rho2d
	//   與 backward.cu 的梯度回傳都不受影響；改變的只有「哪些 tile 被綁進來」。
	float2 cc, ce;
	if (!computeAABB_R(transMat, truncated_R, cc, ce))
		return;
	const float fs = FILTER_SIZE_C * truncated_R;      // 低通圓盤：||pix - center|| <= FilterSize * R
	float bx0 = min(cc.x - ce.x, center.x - fs) - EXACT_SUPPORT_MARGIN_PX;
	float bx1 = max(cc.x + ce.x, center.x + fs) + EXACT_SUPPORT_MARGIN_PX;
	float by0 = min(cc.y - ce.y, center.y - fs) - EXACT_SUPPORT_MARGIN_PX;
	float by1 = max(cc.y + ce.y, center.y + fs) + EXACT_SUPPORT_MARGIN_PX;
#if EXACT_SUPPORT && !EXACT_SUPPORT_GROW && EXACT_SUPPORT_RADIUS
	{	// 「只縮不長」：夾回**同一套公式**下的平坦 3-sigma 盒（不是線性化的那個）
		float2 c3, e3;
		if (computeAABB_R(transMat, 3.f, c3, e3))
		{
			const float f3 = FILTER_SIZE_C * 3.f;
			bx0 = max(bx0, min(c3.x - e3.x, center.x - f3));
			bx1 = min(bx1, max(c3.x + e3.x, center.x + f3));
			by0 = max(by0, min(c3.y - e3.y, center.y - f3));
			by1 = min(by1, max(c3.y + e3.y, center.y + f3));
		}
	}
#endif
	bx0 -= th_dx; bx1 += th_dx; by0 -= th_dy; by1 += th_dy;   // ★ 11-29 固定厚度（沒厚度時是 0）
	getRectMinMax(bx0, bx1, by0, by1, rect_min, rect_max, grid);
	}
	else
	{
	// ⚠ `radius`（=> radii）**刻意不改**：Python 端把它餵進 `_max_radii2D`，而那被
	//   screen_size_prune / vpc 的 c = radii^2 / cost_aware_densify 當成「顆粒的螢幕尺寸與成本」。
	//   不對稱盒的覆蓋半徑含「中心位移」，拿去當尺寸會嚴重失真（位移最大 73,491 px）。
	//   => radii 維持線性化的 3-sigma 對稱半徑（下游行為零變化），rects 只管 binning。
	//   radius > 0 恆成立（>= ceil(3 * FilterSize) = 3），所以 radii > 0 <=> 走到這裡 <=> 盒子非空。
		if (th_dx > 0.f || th_dy > 0.f) radius += ceilf(fmaxf(th_dx, th_dy));   // ★ 11-29 固定厚度（radii 跟著變大，只在開厚度時）
		getRect(center, radius, rect_min, rect_max, grid);
	}
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// compute colors
	if (colors_precomp == nullptr) {
		glm::vec3 result = SPLIT ? (BASIS ? computeColorFromSHBasis(idx, D, (glm::vec3*)orig_points, *cam_pos, shs, shs_rest, clamped)
		                                  : computeColorFromSHSplit(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, shs_rest, clamped))
		                         : computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	depths[idx] = p_view.z;
	radii[idx] = (int)radius;
	points_xy_image[idx] = center;
	// store them in float4
	normal_opacity[idx] = {normal.x, normal.y, normal.z, opacities[idx]};
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
	// 把 rect 存起來給 duplicateWithKeys 用（原本是拿 center/radii 重算一次）。
	// 線性化路徑存的值與 getRect 算的完全一樣 => 逐位元相同。
	rects[idx] = make_ushort4((unsigned short)rect_min.x, (unsigned short)rect_min.y,
	                          (unsigned short)rect_max.x, (unsigned short)rect_max.y);
	// ★ 11-21 反單應 9 個數併進 preprocess（原本另一個 kernel 重讀 means／rotations／scales：forward +1.2%）
	if (aih != nullptr && transMat_precomp == nullptr)
		aihFromGeom(p_world, quat, scale, viewmatrix, intrins.x, intrins.y, intrins.z, intrins.w, aih + 9 * idx);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching
// and rasterizing data.
// ★ 2026-10-02 MODE（lean_render）：把「算了但沒人用」的部分拆成另外的實例，舊路徑的原始碼一字不動。
//   MODE 0  原本的 kernel（幾何 7 通道＋顏色；record_transmittance 由執行期旗標決定）
//   MODE 1  訓練用：只算顏色（＋alpha 通道）。現行配方 normal/dist/depth 權重全為 0 => 幾何通道沒有任何消費者
//   MODE 2  trim pass（record_transmittance）用：只累積 T*alpha 與覆蓋數，不算顏色也不算幾何
//           —— record 模式的呼叫端只取這兩個量，顏色與 7 個通道算完即丟
//   三者的 T 序列、early-out（done）與 record 的計數條件完全相同（都只依賴 alpha 與 T）。
//   MODE 5  ★ 2026-10-19 dist 版 lean：MODE 1 ＋ 深度失真（distortion）通道與它的兩個累積量（dist1／dist2 存 final_T），
//           算式與 MODE 0 逐字相同；法線／深度／中位深度照樣不算。給 lambda_dist > 0 但其他幾何 loss 為 0 的訓練步（使用者 10-19）。
template <uint32_t CHANNELS, int MODE, bool WACC = false>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ transMats,
	const float* __restrict__ depths,
	const float4* __restrict__ normal_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_others,
	float* __restrict__ transmittance,
	int* __restrict__ num_covered_pixels,
	bool record_transmittance,
	uint8_t* __restrict__ pair_used,
	const uint8_t* __restrict__ pix_skip,
	const float* __restrict__ aih)
{
	// ★ 2026-11-21 aih（反單應交點；只在 MODE 1 且非 nullptr 時讀；見 computeAIHCUDA）：每顆面元 9 個數 (q0, q1, x_mu, y_mu, 1/Z_c)，
	//   交點 p' = (0, 0, 1/Z_c) + (x - x_mu) q0 + (y - y_mu) q1、深度 = 1/p'.z、s = p'.xy · 深度。
	//   與外積寫法 p = k x l 數學上相同（p = det(T) · p'），每配對少一次除法與外積；nullptr＝原寫法一字不動。
	// ★ 2026-11-05 pix_skip（只在 lean 訓練 MODE 1／5 且非 nullptr 時讀）：逐像素 1＝不計分（塊外遮罩的 C 區）
	//   => 該像素從一開始就 done：不混合任何顆粒、輸出背景色、T=1、最後貢獻者 0（backward 自然不處理它）。
	//   整個 tile 都是 C 時第一輪的 __syncthreads_count 就整塊結束。V/C 累加也不算這些像素。
	// ★ 2026-10-16 pair_used（只在 MODE 1 且非 nullptr 時寫）：本批每個配對是否被本 tile 任一像素「混合」
	//   （alpha>=1/255、未飽和、未提早結束 => 與 backward 的 valid 條件逐條相同）。沒輪到的配對維持呼叫端 memset 的 0。
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x + 0.5, (float)pix.y + 0.5};

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	constexpr bool LEANLIKE = (MODE == 1 || MODE == 5);   // 訓練用的 lean forward（MODE 5 多算 distortion）
	const bool aih_on = (MODE == 1) && (aih != nullptr) && (g_skipf & 8);   // ★ 11-21 反單應交點（MODE 1 不用深度，只用近平面判準）
	// Done threads can help with fetching, but don't rasterize
	// ★ 2026-11-27 g_skipf 64＝V/C 的「價值只算計分像素」：pix_skip 不再略過像素（照常渲染），只讓這個像素的 T·α 不進 V（C 照算）。
	//   g_skipf 32＝V/C 的「成本只算實際評估的配對」：精確盒（skip_box）與幾何配對遮罩判定沒碰到、整個 warp 跳過的配對不進 C。
	//   兩個位元都不設＝原行為（逐位元相同）。見 renderer `vc_value_mask`／`vc_cost_exact`。
	const bool vc_vm = LEANLIKE && pix_skip != nullptr && (g_skipf & 64);
	const bool vc_cx = (g_skipf & 32) != 0;
	const bool vmask0 = vc_vm && inside && pix_skip[pix_id] != 0;
	bool done = !inside || (LEANLIKE && pix_skip != nullptr && !vc_vm && pix_skip[pix_id] != 0);

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_normal_opacity[BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];
	__shared__ uint8_t s_used[(MODE == 1) ? BLOCK_SIZE : 1];
	const bool rec_pair = (MODE == 1) && (pair_used != nullptr);
	// ★ 2026-10-16 訓練中累加 V/C（取代 trim 的 record pass）：MODE 1 且 record_transmittance=true（rasterizer_impl 在 bit 32 時這樣傳）
	//   => 在與 record pass 完全相同的位置（近平面／power 檢查之後、alpha<1/255 之前）累加 T*alpha 與覆蓋數；
	//   每批先在 shared 累加，批末每個配對一次全域 atomic（同 recordReduceCUDA 的模式）。
	const bool rec_acc = LEANLIKE && record_transmittance;
	__shared__ float s_ta1[LEANLIKE ? BLOCK_SIZE : 1];
	__shared__ int s_cn1[LEANLIKE ? BLOCK_SIZE : 1];
	// ★ 2026-11-16 A-1／A-3：A-1（逐 warp 精確支撐盒跳過）與 A-3（pair_used 改存 8 個 warp 的遮罩）
	const bool a1 = (LEANLIKE || (MODE == 0 && !record_transmittance)) && (g_skipf & 1);   // MODE 0 的 record pass 在 alpha 判斷前就計數 => 不跳
	const bool a3 = rec_pair && (g_skipf & 4);
	__shared__ float4 s_box[(LEANLIKE || MODE == 0) ? BLOCK_SIZE : 1];
	// ★ 11-21 幾何配對遮罩（精確支撐 vs 像素條）：lean（MODE 1／5）與完整路徑非 record（MODE 0）；record pass 在 alpha 判斷前計數 => 不跳
	const bool xc = (aih != nullptr) && (g_skipf & 16) && (LEANLIKE || (MODE == 0 && !record_transmittance));
	__shared__ unsigned char s_xm[(LEANLIKE || MODE == 0) ? BLOCK_SIZE : 1];
	__shared__ unsigned long long s_wm[(MODE == 1) ? BLOCK_SIZE : 1];
	const int wid = block.thread_rank() >> 5;
	const float sx0 = (float)pix_min.x + 0.5f, sx1 = (float)pix_min.x + 15.5f;
	const float sy0 = (float)pix_min.y + 2.f * wid + 0.5f, sy1 = sy0 + 1.f;

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };


#if RENDER_AXUTILITY
	// render axutility ouput
	float D = { 0 };
	float N[3] = {0};
	float dist1 = {0};
	float dist2 = {0};
	float distortion = {0};
	float median_depth = {0};
	float median_weight = {0};
	float median_contributor = {-1};
	float capB = 0.f;                                      // ★ 11-11 逐貢獻深度上限的超出量（CAP_OFFSET）
	float capW = 0.f;                                      // ★ 11-11 落後權重（CAPW_OFFSET）
	const float icap = (MODE == 0 && inside && g_cap_n == W * H) ? g_cap_inv[pix_id] : 0.f;
	float* const cacc_tot = (icap > 0.f) ? g_cacc_tot : nullptr;   // ★ 11-11 逐顆累加（見 g_cacc_*）
	float* const cacc_bh = g_cacc_bh;

#endif

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_normal_opacity[block.thread_rank()] = normal_opacity[coll_id];
			if (aih_on) {   // ★ 11-21 反單應：同樣 3 個 float3 的槽位改放 q0、q1、(x_mu, y_mu, 1/Z_c)
				const float* A = aih + 9 * coll_id;
				collected_Tu[block.thread_rank()] = {A[0], A[1], A[2]};
				collected_Tv[block.thread_rank()] = {A[3], A[4], A[5]};
				collected_Tw[block.thread_rank()] = {A[6], A[7], A[8]};
			} else {
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
			}
			if (a1) {   // 精確支撐盒：alpha >= 1/255 <=> rho <= 2 ln(255 o)；圓錐盒（R）∪ 低通圓盤（FilterSize R）＋外擴 1 px（浮點保險）
				const float op = normal_opacity[coll_id].w;
				float4 bx = make_float4(-1e30f, 1e30f, -1e30f, 1e30f);
				if (op > 1.0f / 255.0f) {
					const float RE = sqrtf(fmaxf(2.f * logf(255.f * op), 1e-12f));
					float2 cc, ce;
					if (computeAABB_R(transMats + 9 * coll_id, RE, cc, ce)) {
						const float2 xy0 = points_xy_image[coll_id]; const float fs = FILTER_SIZE_C * RE;
						bx = make_float4(fminf(cc.x - ce.x, xy0.x - fs) - 1.f, fmaxf(cc.x + ce.x, xy0.x + fs) + 1.f,
						                 fminf(cc.y - ce.y, xy0.y - fs) - 1.f, fmaxf(cc.y + ce.y, xy0.y + fs) + 1.f);
					}
				}
				if (g_thk != nullptr) { const float2 e = g_thk_ext[coll_id]; bx.x -= e.x; bx.y += e.x; bx.z -= e.y; bx.w += e.y; }   // ★ 11-29 固定厚度
				s_box[block.thread_rank()] = bx;
			}
		}
		if (xc && range.x + progress < range.y) {   // ★ 11-21 幾何配對遮罩（每個（tile, 面元）一次）
			const int cid = collected_id[block.thread_rank()];
			s_xm[block.thread_rank()] = (unsigned char)aihTileMask(aih + 9 * cid, aihTauLoose(normal_opacity[cid].w), points_xy_image[cid], pix_min);
			if (g_thk != nullptr) { const float2 e = g_thk_ext[cid]; if (e.x > 0.f || e.y > 0.f) s_xm[block.thread_rank()] = 0xFFu; }   // ★ 11-29 固定厚度：只有厚度投影 >= 0.5 px 的才不用遮罩
		}
		if (rec_pair) s_used[block.thread_rank()] = 0;
		if (a3) s_wm[block.thread_rank()] = 0ull;
		if (rec_acc) { s_ta1[block.thread_rank()] = 0.f; s_cn1[block.thread_rank()] = 0; }
		block.sync();

		// Iterate over current batch
		if (WACC && rec_acc) {
			// ★ 2026-11-05 WACC（使用者 11-05「V/C 累加直接對 forward 作看看」）：訓練中累加 V/C 改成先在 warp 內加總。
			//   原本每個被評估的 (像素, 顆粒) 做兩次 shared atomicAdd，而同一 warp 的 32 條執行緒同時處理同一個 j
			//   => 32 路打同一個位址、整個排隊（10-24 量：增生期 forward 13.0 ms 裡 3.7 ms）。
			//   這裡每個 j 每個 warp：覆蓋數用 ballot＋popc（整數，逐位元相同）、T*alpha 用 5 次 shuffle 加總，只有 lane 0 寫 shared。
			//   為了讓整個 warp 都走到加總點：迴圈不再因單一執行緒 done 而離開（整個 warp 都 done 才離開），原本的 continue 改成跳出 do-while。
			//   混合的算式與順序一字不動 => 渲染應逐位元相同；V 只差浮點加總順序（同 record_reduce）。
			const int nbj = min(BLOCK_SIZE, toDo);
			const int lane = block.thread_rank() & 31;
			for (int j = 0; j < nbj; j++)
			{
				if (__all_sync(0xffffffffu, done)) break;
				float acc_ta = 0.f;
				bool acc_hit = false;
				if (!done) do {
					// Keep track of current position in range
					contributor++;
					if (a1) { const float4 b = s_box[j];
						if (b.y < sx0 || b.x > sx1 || b.w < sy0 || b.z > sy1) { acc_hit = !vc_cx; acc_ta = 0.f; break; } }   // 覆蓋數照算（C 逐位元相同）、V 少掉 < T/255 的項
					if (xc && !((s_xm[j] >> wid) & 1u)) { acc_hit = !vc_cx; acc_ta = 0.f; break; }   // ★ 11-21 幾何配對遮罩（同上的處理）

					// Fisrt compute two homogeneous planes, See Eq. (8)
					float3 Tu = collected_Tu[j];
					float3 Tv = collected_Tv[j];
					float3 Tw = collected_Tw[j];
					float2 s; float rho3d; float near_i;
					if (aih_on) {   // ★ 11-21 反單應：p' = (0,0,1/Z_c) + dx q0 + dy q1（Tu/Tv/Tw 槽位＝q0/q1/(x_mu,y_mu,1/Z_c)）
						const float dxp = pixf.x - Tw.x, dyp = pixf.y - Tw.y;
						const float pz = Tw.z + dxp * Tu.z + dyp * Tv.z;
		#if BACKFACE_CULL
					// May hanle this by replacing a low pass filter,
					// but this case is extremely rare.
					if (pz == 0.0f) break; // there is not intersection
		#endif
						const float wz = 1.0f / pz;
						s = make_float2((dxp * Tu.x + dyp * Tv.x) * wz, (dxp * Tu.y + dyp * Tv.y) * wz);
						rho3d = (s.x * s.x + s.y * s.y);
						near_i = wz;   // 交點深度 = det(T)/p.z = 1/p'.z
					} else {
					float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
					float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
					// cross product of two planes is a line (i.e., homogeneous point), See Eq. (10)
					float3 p = crossProduct(k, l);
		#if BACKFACE_CULL
					// May hanle this by replacing a low pass filter,
					// but this case is extremely rare.
					if (p.z == PZ_ZERO) break; // there is not intersection
		#endif
					// 3d homogeneous point to 2d point on the splat
					s = {p.x / p.z, p.y / p.z};
					// 3d distance. Compute Mahalanobis distance in the canonical splat' space
					rho3d = (s.x * s.x + s.y * s.y);
					near_i = (s.x * Tw.x + s.y * Tw.y) + Tw.z;
					}
					if (g_thk != nullptr) rho3d = thickRho(s, rho3d, g_thk[collected_id[j]]);   // ★ 11-29 固定厚度

					// Add low pass filter according to Botsch et al. [2005],
					// see Eq. (11) from 2DGS paper.
					float2 xy = collected_xy[j];
					float2 d = {xy.x - pixf.x, xy.y - pixf.y};
					// 2d screen distance
					float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y);
					float rho = min(rho3d, rho2d);

					float depth = (rho3d <= rho2d) ? (s.x * Tw.x + s.y * Tw.y) + Tw.z : Tw.z; // splat depth
					if (near_i < NEAR_C) break;
					float4 nor_o = collected_normal_opacity[j];
					float normal[3] = {nor_o.x, nor_o.y, nor_o.z};
					float power = -0.5f * rho;
					// power = -0.5f * 100.f * max(rho - 1, 0.0f);
					if (power > 0.0f)
						break;

					// Eq. (2) from 3D Gaussian splatting paper.
					// Obtain alpha by multiplying with Gaussian opacity
					// and its exponential falloff from mean.
					// Avoid numerical instabilities (see paper appendix).
					float alpha = min(g_alpha_max, nor_o.w * exp(power));
					if (MODE == 2 || (MODE == 0 && record_transmittance)){
						atomicAdd(&transmittance[collected_id[j]], g_record_T ? T : T * alpha);
						atomicAdd(&num_covered_pixels[collected_id[j]], 1);
					}
					acc_ta = vmask0 ? 0.f : T * alpha; acc_hit = true;   // 原本：兩個 shared atomic（整個 warp 打同一個位址）
					if (alpha < 1.0f / 255.0f)
						break;
					float test_T = T * (1 - alpha);
					bool stop_after = false;   // ★ 11-29 alpha 上限 1：這一顆混合完才停
					if (test_T < g_t_sat)
					{
						if (!g_incl_last) { done = true; break; }
						stop_after = true;
					}


		#if RENDER_AXUTILITY
					if (MODE == 0) {
					// Render depth distortion map
					// Efficient implementation of distortion loss, see 2DGS' paper appendix.
					float A = 1-T;
					float mapped_depth = NDC_MAP(depth);
					float error = mapped_depth * mapped_depth * A + dist2 - 2 * mapped_depth * dist1;
					distortion += error * alpha * T;

					if (T > 0.5) {
						median_depth = depth;
						median_weight = alpha * T;
						median_contributor = contributor;
					}
					// Render normal map
					for (int ch=0; ch<3; ch++) N[ch] += normal[ch] * alpha * T;

					// Render depth map
					D += depth * alpha * T;
					if (icap > 0.f) { const float cv = depth * icap - 1.f; if (cv > 0.f) { capB += cv * alpha * T; capW += alpha * T; }   // ★ 11-11（capB 的算式與順序不變）
						if (cacc_tot != nullptr) { atomicAdd(&cacc_tot[collected_id[j]], alpha * T); if (cv > 0.f) atomicAdd(&cacc_bh[collected_id[j]], alpha * T); } }
					// Efficient implementation of distortion loss, see 2DGS' paper appendix.
					dist1 += mapped_depth * alpha * T;
					dist2 += mapped_depth * mapped_depth * alpha * T;
					}
					if (MODE == 5) {
					// ★ 2026-10-19 與 MODE 0 的 distortion 算式逐字相同（只拿掉 median／法線／深度）
					float A = 1-T;
					float mapped_depth = NDC_MAP(depth);
					float error = mapped_depth * mapped_depth * A + dist2 - 2 * mapped_depth * dist1;
					distortion += error * alpha * T;
					dist1 += mapped_depth * alpha * T;
					dist2 += mapped_depth * mapped_depth * alpha * T;
					}
		#endif

					// Eq. (3) from 3D Gaussian splatting paper.
					if (MODE != 2) {
					if (g_tex == nullptr) {
					for (int ch = 0; ch < CHANNELS; ch++)
						C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;
					} else {   // ★ 11-28 面內亮度漸變
					float tf = 1.f;
					if (rho3d <= rho2d) { const float2 tg = g_tex[collected_id[j]]; tf = fmaxf(0.f, 1.f + tg.x * s.x + tg.y * s.y); }
					for (int ch = 0; ch < CHANNELS; ch++)
						C[ch] += features[collected_id[j] * CHANNELS + ch] * tf * alpha * T;
					}
					}
					T = test_T;

					// Keep track of last range entry to update this
					// pixel.
					last_contributor = contributor;
					if (rec_pair) { if (a3) ((volatile unsigned char*)&s_wm[j])[wid] = 1; else s_used[j] = 1; }   // 多個像素同時寫 1 => 良性競爭
					if (stop_after) done = true;
				} while (0);
				const unsigned hm = __ballot_sync(0xffffffffu, acc_hit);
				if (hm) {
					float v = acc_ta;
					for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
					if (lane == 0) { atomicAdd(&s_ta1[j], v); atomicAdd(&s_cn1[j], (int)__popc(hm)); }
				}
			}
		} else
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;
			if (a1) { const float4 b = s_box[j];
				if (b.y < sx0 || b.x > sx1 || b.w < sy0 || b.z > sy1) { if (rec_acc && !vc_cx) atomicAdd(&s_cn1[j], 1); continue; } }
			if (xc && !((s_xm[j] >> wid) & 1u)) { if (rec_acc && !vc_cx) atomicAdd(&s_cn1[j], 1); continue; }   // ★ 11-21 幾何配對遮罩

			// Fisrt compute two homogeneous planes, See Eq. (8)
			float3 Tu = collected_Tu[j];
			float3 Tv = collected_Tv[j];
			float3 Tw = collected_Tw[j];
			float2 s; float rho3d; float near_i;
			if (aih_on) {   // ★ 11-21 反單應：p' = (0,0,1/Z_c) + dx q0 + dy q1（Tu/Tv/Tw 槽位＝q0/q1/(x_mu,y_mu,1/Z_c)）
				const float dxp = pixf.x - Tw.x, dyp = pixf.y - Tw.y;
				const float pz = Tw.z + dxp * Tu.z + dyp * Tv.z;
#if BACKFACE_CULL
			// May hanle this by replacing a low pass filter,
			// but this case is extremely rare.
			if (pz == 0.0f) continue; // there is not intersection
#endif
				const float wz = 1.0f / pz;
				s = make_float2((dxp * Tu.x + dyp * Tv.x) * wz, (dxp * Tu.y + dyp * Tv.y) * wz);
				rho3d = (s.x * s.x + s.y * s.y);
				near_i = wz;   // 交點深度 = det(T)/p.z = 1/p'.z
			} else {
			float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
			float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
			// cross product of two planes is a line (i.e., homogeneous point), See Eq. (10)
			float3 p = crossProduct(k, l);
#if BACKFACE_CULL
			// May hanle this by replacing a low pass filter,
			// but this case is extremely rare.
			if (p.z == PZ_ZERO) continue; // there is not intersection
#endif
			// 3d homogeneous point to 2d point on the splat
			s = {p.x / p.z, p.y / p.z};
			// 3d distance. Compute Mahalanobis distance in the canonical splat' space
			rho3d = (s.x * s.x + s.y * s.y);
			near_i = (s.x * Tw.x + s.y * Tw.y) + Tw.z;
			}
			if (g_thk != nullptr) rho3d = thickRho(s, rho3d, g_thk[collected_id[j]]);   // ★ 11-29 固定厚度

			// Add low pass filter according to Botsch et al. [2005],
			// see Eq. (11) from 2DGS paper.
			float2 xy = collected_xy[j];
			float2 d = {xy.x - pixf.x, xy.y - pixf.y};
			// 2d screen distance
			float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y);
			float rho = min(rho3d, rho2d);

			float depth = (rho3d <= rho2d) ? (s.x * Tw.x + s.y * Tw.y) + Tw.z : Tw.z; // splat depth
			if (near_i < NEAR_C) continue;
			float4 nor_o = collected_normal_opacity[j];
			float normal[3] = {nor_o.x, nor_o.y, nor_o.z};
			float power = -0.5f * rho;
			// power = -0.5f * 100.f * max(rho - 1, 0.0f);
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix).
			float alpha = min(g_alpha_max, nor_o.w * exp(power));
			if (MODE == 2 || (MODE == 0 && record_transmittance)){
				atomicAdd(&transmittance[collected_id[j]], g_record_T ? T : T * alpha);
				atomicAdd(&num_covered_pixels[collected_id[j]], 1);
			}
			if (rec_acc) { if (!vmask0) atomicAdd(&s_ta1[j], T * alpha); atomicAdd(&s_cn1[j], 1); }
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			bool stop_after = false;   // ★ 11-29 alpha 上限 1：這一顆混合完才停
			if (test_T < g_t_sat)
			{
				if (!g_incl_last) { done = true; continue; }
				stop_after = true;
			}


#if RENDER_AXUTILITY
			if (MODE == 0) {
			// Render depth distortion map
			// Efficient implementation of distortion loss, see 2DGS' paper appendix.
			float A = 1-T;
			float mapped_depth = NDC_MAP(depth);
			float error = mapped_depth * mapped_depth * A + dist2 - 2 * mapped_depth * dist1;
			distortion += error * alpha * T;

			if (T > 0.5) {
				median_depth = depth;
				median_weight = alpha * T;
				median_contributor = contributor;
			}
			// Render normal map
			for (int ch=0; ch<3; ch++) N[ch] += normal[ch] * alpha * T;

			// Render depth map
			D += depth * alpha * T;
			if (icap > 0.f) { const float cv = depth * icap - 1.f; if (cv > 0.f) { capB += cv * alpha * T; capW += alpha * T; }   // ★ 11-11（capB 的算式與順序不變）
						if (cacc_tot != nullptr) { atomicAdd(&cacc_tot[collected_id[j]], alpha * T); if (cv > 0.f) atomicAdd(&cacc_bh[collected_id[j]], alpha * T); } }
			// Efficient implementation of distortion loss, see 2DGS' paper appendix.
			dist1 += mapped_depth * alpha * T;
			dist2 += mapped_depth * mapped_depth * alpha * T;
			}
			if (MODE == 5) {
			// ★ 2026-10-19 與 MODE 0 的 distortion 算式逐字相同（只拿掉 median／法線／深度）
			float A = 1-T;
			float mapped_depth = NDC_MAP(depth);
			float error = mapped_depth * mapped_depth * A + dist2 - 2 * mapped_depth * dist1;
			distortion += error * alpha * T;
			dist1 += mapped_depth * alpha * T;
			dist2 += mapped_depth * mapped_depth * alpha * T;
			}
#endif

			// Eq. (3) from 3D Gaussian splatting paper.
			if (MODE != 2) {
			if (g_tex == nullptr) {
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;
			} else {   // ★ 11-28 面內亮度漸變
			float tf = 1.f;
			if (rho3d <= rho2d) { const float2 tg = g_tex[collected_id[j]]; tf = fmaxf(0.f, 1.f + tg.x * s.x + tg.y * s.y); }
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * tf * alpha * T;
			}
			}
			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
			if (rec_pair) { if (a3) ((volatile unsigned char*)&s_wm[j])[wid] = 1; else s_used[j] = 1; }   // 多個像素同時寫 1 => 良性競爭
			if (stop_after) done = true;
		}
		if (rec_pair || rec_acc) {
			block.sync();
			if (rec_pair && range.x + progress < range.y) {
				if (a3) { const unsigned long long v = s_wm[block.thread_rank()]; unsigned m8 = 0;
					for (int b8 = 0; b8 < 8; b8++) if ((v >> (8 * b8)) & 0xffull) m8 |= (1u << b8);
					if (m8) pair_used[range.x + progress] = (uint8_t)m8; }
				else if (s_used[block.thread_rank()]) pair_used[range.x + progress] = 1;
			}
			if (rec_acc && range.x + progress < range.y && s_cn1[block.thread_rank()] > 0) {
				const int gid = collected_id[block.thread_rank()];
				atomicAdd(&transmittance[gid], s_ta1[block.thread_rank()]);
				atomicAdd(&num_covered_pixels[gid], s_cn1[block.thread_rank()]);
			}
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside && MODE != 2)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];

#if RENDER_AXUTILITY
		if (LEANLIKE) out_others[pix_id + ALPHA_OFFSET * H * W] = 1 - T;   // alpha 免費，留著
		if (MODE == 5) {
		final_T[pix_id + H * W] = dist1;
		final_T[pix_id + 2 * H * W] = dist2;
		out_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;
		}
		if (MODE == 0) {
		n_contrib[pix_id + H * W] = median_contributor;
		final_T[pix_id + H * W] = dist1;
		final_T[pix_id + 2 * H * W] = dist2;
		out_others[pix_id + DEPTH_OFFSET * H * W] = D;
		out_others[pix_id + ALPHA_OFFSET * H * W] = 1 - T;
		for (int ch=0; ch<3; ch++) out_others[pix_id + (NORMAL_OFFSET+ch) * H * W] = N[ch];
		out_others[pix_id + MIDDEPTH_OFFSET * H * W] = median_depth;
		out_others[pix_id + DISTORTION_OFFSET * H * W] = distortion;
		out_others[pix_id + MEDIAN_WEIGHT_OFFSET * H * W] = median_weight;
		out_others[pix_id + CAP_OFFSET * H * W] = capB;
		out_others[pix_id + CAPW_OFFSET * H * W] = capW;
		}
#endif
	}
}

// ★ 2026-10-02 audit（純量測，不參與訓練）：每個 (tile, 顆粒) 配對實際發生什麼事。
//   用途：估「tile 精確剔除（StopThePop）」「遮擋尾巴略過（Taming §4.1）」「誤差引導 tile 抽樣」能省多少工作。
//   幾何／遮擋邏輯與 renderCUDA 完全相同（NEAR_PLANE、p.z、power>0、alpha<1/255、T<1e-4 提早結束）。
//   輸出（緩衝區都由呼叫端歸零）：
//     useful_tiles[i]   顆粒 i 在幾個 tile 裡「至少一個像素 alpha >= 1/255」（不管遮擋）＝tile 精確剔除後還留下的配對
//     reached_tiles[i]  顆粒 i 在幾個 tile 裡「至少一個像素在提早結束前處理到它」＝沒被遮擋尾巴吃掉的配對
//     out_others[0]     每像素實際跑的迴圈次數（含 alpha<1/255 被跳過的）＝forward 的逐像素工作量
//     out_others[1]     該像素所在 tile 的配對數（binning 的 range 長度）
//     out_others[2]     每像素實際混合的次數（alpha>=1/255 且未飽和）
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
auditCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ transMats,
	const float4* __restrict__ normal_opacity,
	float* __restrict__ out_others,
	float* __restrict__ reached_tiles,
	int* __restrict__ useful_tiles)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x + 0.5, (float)pix.y + 0.5};
	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_normal_opacity[BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];
	__shared__ int s_geo[BLOCK_SIZE];
	__shared__ int s_reach[BLOCK_SIZE];

	float T = 1.0f;
	float n_proc = 0.f, n_blend = 0.f;
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		block.sync();
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_normal_opacity[block.thread_rank()] = normal_opacity[coll_id];
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
		}
		s_geo[block.thread_rank()] = 0;
		s_reach[block.thread_rank()] = 0;
		block.sync();
		const int nb = min(BLOCK_SIZE, toDo);
		for (int j = 0; inside && j < nb; j++)
		{
			const bool live = !done;
			if (live) { s_reach[j] = 1; n_proc += 1.f; }
			float3 Tu = collected_Tu[j];
			float3 Tv = collected_Tv[j];
			float3 Tw = collected_Tw[j];
			float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
			float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
			float3 p = crossProduct(k, l);
#if BACKFACE_CULL
			if (p.z == PZ_ZERO) continue;
#endif
			float2 s = {p.x / p.z, p.y / p.z};
			float rho3d = (s.x * s.x + s.y * s.y);
			float2 xy = collected_xy[j];
			float2 d = {xy.x - pixf.x, xy.y - pixf.y};
			float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y);
			float rho = min(rho3d, rho2d);
			if ((s.x * Tw.x + s.y * Tw.y) + Tw.z < NEAR_C) continue;
			float4 nor_o = collected_normal_opacity[j];
			float power = -0.5f * rho;
			if (power > 0.0f) continue;
			float alpha = min(g_alpha_max, nor_o.w * exp(power));
			if (alpha < 1.0f / 255.0f) continue;
			s_geo[j] = 1;
			if (!live) continue;
			float test_T = T * (1 - alpha);
			if (test_T < g_t_sat) { done = true; if (!g_incl_last) continue; }   // ★ 11-29 alpha 上限 1：混合完才停
			T = test_T;
			n_blend += 1.f;
		}
		block.sync();
		if (range.x + progress < range.y)
		{
			const int id = collected_id[block.thread_rank()];
			if (s_geo[block.thread_rank()]) atomicAdd(&useful_tiles[id], 1);
			if (s_reach[block.thread_rank()]) atomicAdd(&reached_tiles[id], 1.0f);
		}
	}
	if (inside)
	{
		out_others[0 * H * W + pix_id] = n_proc;
		out_others[1 * H * W + pix_id] = (float)(range.y - range.x);
		out_others[2 * H * W + pix_id] = n_blend;
	}
}

// ★ 2026-10-03 record_reduce（MODE 4）：trim pass 的 record，**先在 block 內加總、每個 (tile, 顆粒) 只做一次 global atomic**。
//   原本 MODE 0/2 是每個被評估的 (像素, 顆粒) 都做 2 個 global atomicAdd（在 alpha<1/255 判斷之前），同一 warp 的 32 條
//   執行緒打同一個位址 => atomic 綁死（lean 後 trim 約佔增生期每步 37%，而 lean 對它只省 1~2%）。
//   語意逐條照 renderCUDA：p.z==0 跳過／NEAR_PLANE 跳過／power>0 跳過／記錄 T*alpha 與 1（在 alpha 判斷之前）／
//   alpha<1/255 不更新 T／test_T<1e-4 => done（該顆已記錄）。done 的執行緒貢獻 0 而不離開迴圈（warp 歸約要全員參與）。
//   覆蓋數是整數 => 逐位元相同；T*alpha 只差浮點加總順序。
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
recordReduceCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ transMats,
	const float4* __restrict__ normal_opacity,
	float* __restrict__ transmittance,
	int* __restrict__ num_covered_pixels)
{
	auto block = cg::this_thread_block();
	auto warp = cg::tiled_partition<32>(block);
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	float2 pixf = { (float)pix.x + 0.5, (float)pix.y + 0.5};
	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_normal_opacity[BLOCK_SIZE];
	__shared__ float3 collected_Tu[BLOCK_SIZE];
	__shared__ float3 collected_Tv[BLOCK_SIZE];
	__shared__ float3 collected_Tw[BLOCK_SIZE];
	__shared__ float s_ta[BLOCK_SIZE];
	__shared__ int s_cnt[BLOCK_SIZE];

	float T = 1.0f;
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_normal_opacity[block.thread_rank()] = normal_opacity[coll_id];
			collected_Tu[block.thread_rank()] = {transMats[9 * coll_id+0], transMats[9 * coll_id+1], transMats[9 * coll_id+2]};
			collected_Tv[block.thread_rank()] = {transMats[9 * coll_id+3], transMats[9 * coll_id+4], transMats[9 * coll_id+5]};
			collected_Tw[block.thread_rank()] = {transMats[9 * coll_id+6], transMats[9 * coll_id+7], transMats[9 * coll_id+8]};
		}
		s_ta[block.thread_rank()] = 0.f;
		s_cnt[block.thread_rank()] = 0;
		block.sync();
		const int nb = min(BLOCK_SIZE, toDo);
		const bool warp_done = warp.all(done);
		for (int j = 0; !warp_done && j < nb; j++)
		{
			float v = 0.f;
			int c = 0;
			if (!done)
			{
				float3 Tu = collected_Tu[j];
				float3 Tv = collected_Tv[j];
				float3 Tw = collected_Tw[j];
				float3 k = {-Tu.x + pixf.x * Tw.x, -Tu.y + pixf.x * Tw.y, -Tu.z + pixf.x * Tw.z};
				float3 l = {-Tv.x + pixf.y * Tw.x, -Tv.y + pixf.y * Tw.y, -Tv.z + pixf.y * Tw.z};
				float3 p = crossProduct(k, l);
				bool ok = true;
#if BACKFACE_CULL
				if (p.z == PZ_ZERO) ok = false;
#endif
				if (ok)
				{
					float2 s = {p.x / p.z, p.y / p.z};
					float rho3d = (s.x * s.x + s.y * s.y);
					if (g_thk != nullptr) rho3d = thickRho(s, rho3d, g_thk[collected_id[j]]);   // ★ 11-29 固定厚度（trim record 同一個 alpha）
					float2 xy = collected_xy[j];
					float2 d = {xy.x - pixf.x, xy.y - pixf.y};
					float rho2d = FILTER_INV_SQ_C * (d.x * d.x + d.y * d.y);
					float rho = min(rho3d, rho2d);
					if ((s.x * Tw.x + s.y * Tw.y) + Tw.z >= NEAR_C)
					{
						float power = -0.5f * rho;
						if (power <= 0.0f)
						{
							float4 nor_o = collected_normal_opacity[j];
							float alpha = min(g_alpha_max, nor_o.w * exp(power));
							v = g_record_T ? T : T * alpha;
							c = 1;
							if (alpha >= 1.0f / 255.0f)
							{
								float test_T = T * (1 - alpha);
								if (test_T < g_t_sat) {
									done = true;
									if (g_incl_last) T = test_T;   // ★ 11-29 alpha 上限 1
								} else
									T = test_T;
							}
						}
					}
				}
			}
			const float vs = cg::reduce(warp, v, cg::plus<float>());
			const int cs = cg::reduce(warp, c, cg::plus<int>());
			if (warp.thread_rank() == 0 && cs > 0)
			{
				atomicAdd(&s_ta[j], vs);
				atomicAdd(&s_cnt[j], cs);
			}
		}
		block.sync();
		if (range.x + progress < range.y && s_cnt[block.thread_rank()] > 0)
		{
			atomicAdd(&transmittance[collected_id[block.thread_rank()]], s_ta[block.thread_rank()]);
			atomicAdd(&num_covered_pixels[collected_id[block.thread_rank()]], s_cnt[block.thread_rank()]);
		}
	}
}

void FORWARD::setAlphaMax(float a)
{
	static float cur = -1.f;
	if (a != cur) { cudaMemcpyToSymbol(g_alpha_max, &a, sizeof(float)); cur = a; }
}

void FORWARD::setDepthCap(const float* cap_inv, int n)
{
	cudaMemcpyToSymbol(g_cap_inv, &cap_inv, sizeof(const float*));
	cudaMemcpyToSymbol(g_cap_n, &n, sizeof(int));
}

// ★ 2026-11-11 逐顆累加「落在上限後面的 T·α」與「有上限像素上的 T·α」（見 g_cacc_*）；nullptr＝關
void FORWARD::setSurfThick(const float* thk, float* ext)
{
	const float4* t = reinterpret_cast<const float4*>(thk);
	float2* e = reinterpret_cast<float2*>(ext);
	cudaMemcpyToSymbol(g_thk, &t, sizeof(const float4*));
	cudaMemcpyToSymbol(g_thk_ext, &e, sizeof(float2*));
}

void FORWARD::setSurfTex(const float* tex)
{
	const float2* t = reinterpret_cast<const float2*>(tex);
	cudaMemcpyToSymbol(g_tex, &t, sizeof(const float2*));
}

void FORWARD::setDepthCapAcc(float* bh, float* tot)
{
	cudaMemcpyToSymbol(g_cacc_bh, &bh, sizeof(float*));
	cudaMemcpyToSymbol(g_cacc_tot, &tot, sizeof(float*));
}

void FORWARD::setSkipFlags(int f)
{
	static int cur = -1;
	if (f != cur) { cudaMemcpyToSymbol(g_skipf, &f, sizeof(int)); cur = f; }
}

void FORWARD::setInclLast(bool on)
{
	static int cur = -1;
	const int v = on ? 1 : 0;
	if (v != cur) { const bool b = on; cudaMemcpyToSymbol(g_incl_last, &b, sizeof(bool)); cur = v; }
}

void FORWARD::setTSat(float t)
{
	static float cur = -1.f;
	if (t != cur) { cudaMemcpyToSymbol(g_t_sat, &t, sizeof(float)); cur = t; }
}

void FORWARD::setRecordT(bool on)
{
	static int cur = -1;                       // 只在值改變時才寫裝置端旗標
	const int v = on ? 1 : 0;
	if (v != cur) { cudaMemcpyToSymbol(g_record_T, &v, sizeof(int)); cur = v; }
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	float focal_x, float focal_y,
	const float2* means2D,
	const float* colors,
	const float* transMats,
	const float* depths,
	const float4* normal_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* out_others,
	float* transmittance,
	int* num_covered_pixels,
	bool record_transmittance,
	int mode,
	uint8_t* pair_used,
	const uint8_t* pix_skip,
	bool wacc,
	const float* aih)
{
#define _RENDER_ARGS ranges, point_list, W, H, focal_x, focal_y, means2D, colors, transMats, depths, \
		normal_opacity, final_T, n_contrib, bg_color, out_color, out_others, transmittance, num_covered_pixels, record_transmittance, pair_used, pix_skip, aih
	if (mode == 3) { auditCUDA << <grid, block >> > (ranges, point_list, W, H, means2D, transMats, normal_opacity,
		out_others, transmittance, num_covered_pixels); return; }
	if (mode == 4) { recordReduceCUDA << <grid, block >> > (ranges, point_list, W, H, means2D, transMats, normal_opacity,
		transmittance, num_covered_pixels); return; }
	// ★ 2026-11-05 wacc：訓練中累加 V/C 走 warp 先加總的版本（只在 mode 1／5 且有累加時；見 renderCUDA 的 WACC）
	if (mode == 1) { if (wacc) renderCUDA<NUM_CHANNELS, 1, true> << <grid, block >> > (_RENDER_ARGS); else renderCUDA<NUM_CHANNELS, 1> << <grid, block >> > (_RENDER_ARGS); return; }
	if (mode == 2) { renderCUDA<NUM_CHANNELS, 2> << <grid, block >> > (_RENDER_ARGS); return; }
	if (mode == 5) { if (wacc) renderCUDA<NUM_CHANNELS, 5, true> << <grid, block >> > (_RENDER_ARGS); else renderCUDA<NUM_CHANNELS, 5> << <grid, block >> > (_RENDER_ARGS); return; }   // ★ 2026-10-19 dist 版 lean
#undef _RENDER_ARGS
	renderCUDA<NUM_CHANNELS, 0> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		focal_x, focal_y,
		means2D,
		colors,
		transMats,
		depths,
		normal_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_others,
		transmittance,
		num_covered_pixels,
		record_transmittance,
		nullptr,
		nullptr,
		nullptr);
}


void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
	const glm::vec2* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	bool* clamped,
	const float* transMat_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, const int H,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy, const float pp_shifty,
	int* radii,
	float2* means2D,
	float* depths,
	float* transMats,
	float* rgb,
	float4* normal_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	ushort4* rects,
	bool exact_conic_aabb,
	bool prefiltered,
	const float* shs_rest,
	float* aih)
{
#define PRE_ARGS P, D, M, means3D, scales, scale_modifier, rotations, opacities, shs, clamped, transMat_precomp, colors_precomp, \
		viewmatrix, projmatrix, cam_pos, W, H, tan_fovx, tan_fovy, pp_shifty, focal_x, focal_y, radii, means2D, depths, transMats, \
		rgb, normal_opacity, grid, tiles_touched, rects, exact_conic_aabb, prefiltered, shs_rest, aih
	if (shs_rest != nullptr && s_shK_f > 0) {   // ★ 11-21 晚 SH 可觀測子空間基底
		preprocessCUDA<NUM_CHANNELS, true, true> << <(P + 255) / 256, 256 >> > (PRE_ARGS);
		return;
	}
	if (shs_rest != nullptr) {   // ★ 2026-10-24 SH 分開存放
		preprocessCUDA<NUM_CHANNELS, true> << <(P + 255) / 256, 256 >> > (PRE_ARGS);
		return;
	}
#undef PRE_ARGS
	preprocessCUDA<NUM_CHANNELS, false> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		clamped,
		transMat_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy, pp_shifty,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		transMats,
		rgb,
		normal_opacity,
		grid,
		tiles_touched,
		rects,
		exact_conic_aabb,
		prefiltered,
		nullptr,
		aih
		);
}
