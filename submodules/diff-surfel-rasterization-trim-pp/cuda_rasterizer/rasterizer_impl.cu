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

#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"
#include "backward.h"

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
__global__ void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 p_view;
	present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Gaussian / tile overlaps.
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	const ushort4* rects,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		// rect 由 preprocess 存好（不再重算）：精確圓錐盒是**不對稱**的，
		// 用 center + radii 重建不出來。線性化路徑存的值與 getRect 相同 => 逐位元不變。
		const ushort4 r4 = rects[idx];
		uint2 rect_min = {r4.x, r4.y};
		uint2 rect_max = {r4.z, r4.w};

		// For each tile that the bounding rect overlaps, emit a
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth.
		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// ★ 2026-10-03 tile_cull（StopThePop §3.4 的 2DGS 版）：(tile, 顆粒) 配對只有在**該 tile 內至少一個像素可能 alpha >= 1/255**
//   時才綁進來。renderCUDA／backward 對 alpha < 1/255 的取樣本來就 `continue`（不改 T、不累積、零梯度）
//   => 被剔除的配對對影像與梯度的貢獻恰為 0 => 渲染逐位元相同（只少了排序、載入、迴圈）。
//   上界是**保守**的（只會多留、不會多剔）：
//     rho = min(rho3d, rho2d)，alpha = min(0.99, o*exp(-rho/2))
//     rho2d 下界：像素中心矩形到投影中心的最近距離
//     rho3d 下界：像素 -> splat UV 是單應 p = k x l = Tu x Tv - y (Tu x Tw) - x (Tw x Tv)（xy 項因 Tw x Tw = 0 消失）
//                 => 矩形的像是凸四邊形（四角 p.z 同號時）；原點在內 => 0，否則到四邊的最近距離
//                 四角 p.z 不同號或接近 0 => 不剔
//   NEAR_PLANE、p.z==0 的跳過條件只會讓實際貢獻更少 => 忽略它們仍是保守的。
//   ⚠ 只用在非 record 的呼叫：record（trim pass）在 alpha 判斷**之前**就累積 T*alpha 與覆蓋數 => 剔除會改變 trim 判準。
//   ⚠ `tiles` 輸出（逐顆 tile 數）會變成剔除後的數 => 用 tiles 當成本的機制（exact_tile_cost）語意會變。
//   ⚠ 新 kernel，不碰 preprocessCUDA（那裡多一行程式碼就會擾動基準路徑的 codegen，見 forward.cu 註解）。
__device__ __forceinline__ float segDist2(float2 a, float2 b)
{
	// 原點到線段 ab 的距離平方
	float2 ab = {b.x - a.x, b.y - a.y};
	float L = ab.x * ab.x + ab.y * ab.y;
	float t = L > 0.f ? -(a.x * ab.x + a.y * ab.y) / L : 0.f;
	t = fminf(fmaxf(t, 0.f), 1.f);
	float2 q = {a.x + t * ab.x, a.y + t * ab.y};
	return q.x * q.x + q.y * q.y;
}

__device__ __forceinline__ bool tileMayContribute(int tx, int ty, int W, int H, float2 c, const float* T9, float o)
{
	const float thr = 2.f * logf(255.f * o);          // rho <= thr 才可能 alpha >= 1/255
	if (!(thr > 0.f))
		return true;                                  // 不該發生（EXACT_SUPPORT 已丟掉 o<=1/255）；保守起見保留
	const float lim = thr * (1.f + 1e-3f) + 1e-3f;     // 浮點保守量
	const float x0 = tx * BLOCK_X + 0.5f, x1 = (float)min(tx * BLOCK_X + BLOCK_X - 1, W - 1) + 0.5f;
	const float y0 = ty * BLOCK_Y + 0.5f, y1 = (float)min(ty * BLOCK_Y + BLOCK_Y - 1, H - 1) + 0.5f;
	const float dx = fmaxf(fmaxf(x0 - c.x, c.x - x1), 0.f);
	const float dy = fmaxf(fmaxf(y0 - c.y, c.y - y1), 0.f);
	if (FilterInvSquare * (dx * dx + dy * dy) <= lim)
		return true;
	const float3 Tu = {T9[0], T9[1], T9[2]}, Tv = {T9[3], T9[4], T9[5]}, Tw = {T9[6], T9[7], T9[8]};
	const float xs[4] = {x0, x1, x1, x0}, ys[4] = {y0, y0, y1, y1};
	float2 q[4];
	float pz0 = 0.f;
	for (int i = 0; i < 4; i++)
	{
		float3 k = {-Tu.x + xs[i] * Tw.x, -Tu.y + xs[i] * Tw.y, -Tu.z + xs[i] * Tw.z};
		float3 l = {-Tv.x + ys[i] * Tw.x, -Tv.y + ys[i] * Tw.y, -Tv.z + ys[i] * Tw.z};
		float3 p = crossProduct(k, l);
		if (i == 0) pz0 = p.z;
		if (!(fabsf(p.z) > 1e-12f) || (p.z > 0.f) != (pz0 > 0.f))
			return true;                              // 跨過消失線或退化 => 不剔
		q[i] = {p.x / p.z, p.y / p.z};
	}
	// 原點是否在凸四邊形內（四個邊的叉積同號）
	bool pos = false, neg = false;
	float d2 = 3.4e38f;
	for (int i = 0; i < 4; i++)
	{
		float2 a = q[i], b = q[(i + 1) & 3];
		float cr = a.x * b.y - a.y * b.x;
		pos |= cr > 0.f; neg |= cr < 0.f;
		d2 = fminf(d2, segDist2(a, b));
	}
	if (!(pos && neg))
		return true;                                  // 原點在內（或在邊上）
	return d2 <= lim;
}

__global__ void cullTilesCUDA(int P, const int* radii, const ushort4* rects, const float* transMats,
	const float4* normal_opacity, const float2* points_xy, int W, int H, uint32_t* tiles_touched)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || radii[idx] <= 0)
		return;
	const ushort4 r = rects[idx];
	const float o = normal_opacity[idx].w;
	uint32_t n = 0;
	for (int y = r.y; y < r.w; y++)
		for (int x = r.x; x < r.z; x++)
			n += tileMayContribute(x, y, W, H, points_xy[idx], transMats + 9 * idx, o) ? 1u : 0u;
	tiles_touched[idx] = n;
}

__global__ void duplicateWithKeysCulled(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	const ushort4* rects,
	const float* transMats,
	const float4* normal_opacity,
	int W, int H,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || radii[idx] <= 0)
		return;
	uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
	const uint32_t end = offsets[idx];
	const ushort4 r = rects[idx];
	const float o = normal_opacity[idx].w;
	for (int y = r.y; y < r.w; y++)
		for (int x = r.x; x < r.z; x++)
		{
			if (!tileMayContribute(x, y, W, H, points_xy[idx], transMats + 9 * idx, o) || off >= end)
				continue;
			uint64_t key = y * grid.x + x;
			key <<= 32;
			key |= *((uint32_t*)&depths[idx]);
			gaussian_keys_unsorted[off] = key;
			gaussian_values_unsorted[off] = idx;
			off++;
		}
}

// Check keys to see if it is at the start/end of one tile's range in
// the full sorted list. If yes, write start/end of this tile.
// Run once per instanced (duplicated) Gaussian ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
	checkFrustum << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		viewmatrix, projmatrix,
		present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.transMat, P * 9, 128);
	obtain(chunk, geom.normal_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	obtain(chunk, geom.rects, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	if (with_aih) obtain(chunk, geom.aih, P * 9, 128); else geom.aih = nullptr;   // ★ 11-21 放最後、需要才配置（見 .h）
	return geom;
}
bool CudaRasterizer::GeometryState::with_aih = true;

// ★ 2026-11-21 晚 SH 可觀測子空間基底（紀錄/實驗分析/40）：forward／backward 各一份常數記憶體，一起設
void CudaRasterizer::Rasterizer::setShBasis(const float* U, int K)
{
	FORWARD::setShBasis(U, K);
	BACKWARD::setShBasis(U, K);
}
void CudaRasterizer::Rasterizer::setShWhite(bool w)   // ★ 11-29 白色秩 1（rasterize_points 依 shs_rest 最後一維＝1 自動設）
{
	FORWARD::setShWhite(w);
	BACKWARD::setShWhite(w);
}

// ★ 2026-11-11 逐像素深度上限圖：forward／backward 兩個翻譯單元各有一份裝置端全域，一起設
void CudaRasterizer::Rasterizer::setDepthCap(const float* cap_inv, int n)
{
	FORWARD::setDepthCap(cap_inv, n);
	BACKWARD::setDepthCap(cap_inv, n);
}

// ★ 2026-11-13 規格 3 §4-3：B 的梯度模式（只有 backward 用）
void CudaRasterizer::Rasterizer::setDepthCapGradMode(int mode)
{
	BACKWARD::setDepthCapGradMode(mode);
}

// ★ 2026-11-11 只有 forward 用（backward 不讀）
void CudaRasterizer::Rasterizer::setDepthCapAcc(float* bh, float* tot)
{
	FORWARD::setDepthCapAcc(bh, tot);
}

// ★ 2026-11-28 面內亮度漸變：forward 只讀 tex；backward 讀 tex、寫 dtex
// ★ 2026-11-29 固定厚度：forward 讀 thk、寫 ext（preprocess）；backward 讀 thk／ext、寫 dthk
// ★ 2026-11-29 移除影響 R：只有 backward（lean 的 renderCUDA_opt）寫
void CudaRasterizer::Rasterizer::setRemovalAcc(float* racc)
{
	BACKWARD::setRemovalAcc(racc);
}

void CudaRasterizer::Rasterizer::setSurfThick(const float* thk, float* dthk, float* ext)
{
	FORWARD::setSurfThick(thk, ext);
	BACKWARD::setSurfThick(thk, dthk, ext);
}

void CudaRasterizer::Rasterizer::setSurfTex(const float* tex, float* dtex)
{
	FORWARD::setSurfTex(tex);
	BACKWARD::setSurfTex(tex, dtex);
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N * 3, 128);
	obtain(chunk, img.n_contrib, N * 2, 128);
	obtain(chunk, img.ranges, N, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	obtain(chunk, binning.pair_used, P, 128);
	return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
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
	int* radii,
	bool debug,
	int* out_tiles,
	bool exact_conic_aabb,
	int lean,   // 0 舊路徑／1 lean／3 audit（見 forward.cu auditCUDA）
	const float* shs_rest,
	const uint8_t* pix_skip)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	// ★ 2026-11-21 lean bit 16384 = 反單應交點、bit 32768 = 幾何配對遮罩：兩者都要每顆 9 個數，preprocess 順便寫（forward.cu aihFromGeom）
	//   只有這時才配置 geomState.aih（11-21 之前無條件配置，旗標全關也每顆多 36 B）
	const bool aih_f = ((lean & 16384) || (lean & 32768)) && !record_transmittance && transMat_precomp == nullptr;
	GeometryState::with_aih = aih_f;
	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);
	GeometryState::with_aih = true;   // backward 解析緩衝時只算指標（見 .h）

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec2*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		transMat_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy, pp_shifty,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.transMat,
		geomState.rgb,
		geomState.normal_opacity,
		tile_grid,
		geomState.tiles_touched,
		geomState.rects,
		exact_conic_aabb,
		prefiltered,
		shs_rest,
		aih_f ? geomState.aih : nullptr
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	// ★ 2026-10-03 旗標位元（Python 包裝層組成，見 __init__.py）：1 lean／2 audit（固定傳 3）／4 record_reduce／8 tile_cull
	const bool flag_audit = (lean & 2) != 0;
	const bool tile_cull = (lean & 8) && !record_transmittance && !flag_audit;
	const float* transMat_bin = transMat_precomp != nullptr ? transMat_precomp : geomState.transMat;
	if (tile_cull)
		cullTilesCUDA << <(P + 255) / 256, 256 >> > (P, radii, geomState.rects, transMat_bin,
			geomState.normal_opacity, geomState.means2D, width, height, geomState.tiles_touched);
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// ★ 逐顆 tile 數。InclusiveSum 的輸出寫到 `point_offsets`，**沒有覆蓋** `tiles_touched`，
	//   所以這裡拿到的仍是逐顆的原值。只是一次 device-to-device 複製，不輸出就完全不付。
	if (out_tiles != nullptr)
		CHECK_CUDA(cudaMemcpy(out_tiles, geomState.tiles_touched, P * sizeof(uint32_t), cudaMemcpyDeviceToDevice), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key
	// and corresponding dublicated Gaussian indices to be sorted
	if (tile_cull)
		duplicateWithKeysCulled << <(P + 255) / 256, 256 >> > (
			P, geomState.means2D, geomState.depths, geomState.point_offsets,
			binningState.point_list_keys_unsorted, binningState.point_list_unsorted,
			radii, geomState.rects, transMat_bin, geomState.normal_opacity, width, height, tile_grid);
	else
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		geomState.rects,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	const float* transMat_ptr = transMat_precomp != nullptr ? transMat_precomp : geomState.transMat;
	// ★ 2026-10-16 bit 16 = 配對貢獻 bit。只有 lean 訓練 forward（mode 1）會記；其他 mode 一律填 1（backward 不擠任何配對 => 等同沒開）
	// ★ 2026-10-19 bit 64 = dist 版 lean（訓練 forward 多算 distortion => MODE 5）
	const int fmode = flag_audit ? 3 : ((record_transmittance && (lean & 4)) ? 4 : ((lean & 1) ? (record_transmittance ? 2 : ((lean & 64) ? 5 : 1)) : 0));
	uint8_t* pair_used = nullptr;
	if ((lean & 16) && num_rendered > 0) {
		CHECK_CUDA(cudaMemset(binningState.pair_used, fmode == 1 ? 0 : 0xFF, num_rendered), debug)   // ★ 11-16：非 mode 1 填全 1（A-3 的 8 個 warp 位元都開）
		if (fmode == 1) pair_used = binningState.pair_used;
	}
	// ★ 2026-11-16 A-1／A-3（Fable；使用者「要改 cuda 的都同意」）：bit 4096＝逐 warp 精確支撐盒跳過（lean 與非 record 的完整路徑）、
	//   bit 8192＝配對位元改存 8 個 warp 的遮罩（需 bit 16）。預設都關＝原行為。
	// ★ 2026-11-21 bit 32768＝精確支撐 vs 像素條（需 bit 4096 skip_box 與 bit 16384 反單應；forward MODE 1）
	// ★ 2026-11-27 bit 65536＝V/C 成本只算實際評估的配對（forward g_skipf 32）、bit 131072＝V/C 價值只算計分像素（g_skipf 64；pix_skip 改當價值遮罩）
	FORWARD::setSkipFlags(((lean & 4096) ? 1 : 0) | ((lean & 8192) ? 4 : 0) | ((lean & 16384) ? 8 : 0) | ((lean & 32768) ? 16 : 0)
	                      | ((lean & 65536) ? 32 : 0) | ((lean & 131072) ? 64 : 0));
	FORWARD::setRecordT((lean & 256) != 0);   // ★ 2026-11-07 bit 256 = record 模式累加 Σ T（逐顆可見度）
	FORWARD::setTSat((lean & 524288) ? 0.01f : ((lean & 1024) ? 0.001f : ((lean & 2048) ? 0.00001f : 0.0001f)));   // ★ 2026-11-08 bit 1024 = 飽和門檻 1e-3、bit 2048 = 1e-5（原 1e-4）；★ 12-05 bit 524288 = 1e-2
	FORWARD::setAlphaMax((lean & 262144) ? 0.999999f : ((lean & 512) ? 0.999f : 0.99f));   // ★ 2026-11-07 bit 512 = alpha 上限 0.999；★ 11-29 bit 262144 = 上限 1（1−1e-6）
	FORWARD::setInclLast((lean & (262144 | 1048576)) != 0);   // ★ 11-29 上限 1：飽和的那一顆混合完才停；★ 12-05 bit 1048576 = 只開「混合完才停」（alpha 上限不變；backward 不用旗標：從最後貢獻者往回走）
	CHECK_CUDA(FORWARD::render(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		focal_x, focal_y,
		geomState.means2D,
		feature_ptr,
		transMat_ptr,
		geomState.depths,
		geomState.normal_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		background,
		out_color,
		out_others,
		transmittance,
		num_covered_pixels,
		// ★ 2026-10-16 bit 32＝訓練中累加 V/C：MODE 1 收到 record_transmittance=true 時在訓練 forward 裡順便累加（見 forward.cu rec_acc）
		record_transmittance || ((lean & 32) && (fmode == 1 || fmode == 5)),
		// lean：訓練 => 只算顏色（MODE 1）；record => 只算 T*alpha 與覆蓋數（MODE 2）。見 forward.cu
		fmode, pair_used,
		// ★ 2026-11-05 不計分像素只在 lean 訓練 forward（MODE 1／5）略過；完整路徑、record、audit 一律不略過
		(fmode == 1 || fmode == 5) ? pix_skip : nullptr,
		// ★ 2026-11-05 bit 128 = 訓練中累加 V/C 走 warp 先加總（forward.cu renderCUDA 的 WACC）
		(lean & 128) != 0 && (fmode == 1 || fmode == 5),
		// ★ 2026-11-21 反單應 9 個數：MODE 1 拿來算交點（位元 8）、MODE 0／1／5 拿來算幾何配對遮罩（位元 16）
		(aih_f && (fmode == 0 || fmode == 1 || fmode == 5)) ? geomState.aih : nullptr), debug)

	return num_rendered;
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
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
	char* img_buffer,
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
	int geom_grad,
	float* shs_rest,
	float* dL_dsh_rest,
	const ShAdamArgs* sh_adam)
{
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;
	const float* depth_ptr = geomState.depths;
	const float* transMat_ptr = (transMat_precomp != nullptr) ? transMat_precomp : geomState.transMat;
	BACKWARD::setBwdWMin((geom_grad & 65536) ? 0.005f : ((geom_grad & 32768) ? 0.002f : 0.f));   // ★ 12-06 bit 32768 = 反向截斷 0.002、bit 65536 = 0.005
	BACKWARD::setSatGrad((geom_grad & 16384) != 0);   // ★ 11-29 bit 16384 = 截斷的配對不回傳 G／opacity 梯度（面元核心飽和）
	BACKWARD::setAlphaMax((geom_grad & 8192) ? 0.999999f : ((geom_grad & 128) ? 0.999f : 0.99f));   // ★ 11-29 bit 8192 = 上限 1（1−1e-6，與 forward 相同）
	//   // ★ 2026-11-07 bit 128 = alpha 上限 0.999（與 forward 相同）
	// ★ 2026-11-16 backward 旗標 bit 256＝逐 warp 精確支撐盒跳過（opt 與 GEOM 兩條路徑）、bit 512＝逐 warp 配對位元（需 bit 16；同時把近平面判準改成跟 forward 一樣）
	BACKWARD::setSkipFlags(((geom_grad & 256) ? 2 : 0) | ((geom_grad & 512) ? 4 : 0) | ((geom_grad & 2048) ? 16 : 0) | ((geom_grad & 4096) ? 32 : 0));
	CHECK_CUDA(BACKWARD::render(
		tile_grid,
		block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		focal_x, focal_y,
		background,
		geomState.means2D,
		geomState.normal_opacity,
		color_ptr,
		transMat_ptr,
		depth_ptr,
		imgState.accum_alpha,
		imgState.n_contrib,
		dL_dpix,
		dL_depths,
		dL_dtransMat,
		(float3*)dL_dmean2D,
		dL_dnormal,
		dL_dopacity,
		dL_dcolor,
		geom_grad,
		// ★ 2026-10-16 bit 16：用 forward 記下的配對貢獻 bit（forward 同一個旗標；非 lean 時 forward 已把它填成全 1）
		(geom_grad & 16) ? binningState.pair_used : nullptr,
		// ★ 2026-11-21 bit 1024 = 反單應交點（forward 同一步已由 lean bit 16384 填好 geomState.aih；BACKWARD::render 再判斷是否適用）
		(geom_grad & (1024 | 2048)) ? geomState.aih : nullptr), debug)

	// Take care of the rest of preprocessing. Was the precomputed covariance
	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	// const float* transMat_ptr = (transMat_precomp != nullptr) ? transMat_precomp : geomState.transMat;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		(glm::vec2*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		transMat_ptr,
		viewmatrix,
		projmatrix,
		focal_x, focal_y,
		tan_fovx, tan_fovy, pp_shifty,
		(glm::vec3*)campos,
		(float3*)dL_dmean2D, // gradient inputs
		dL_dnormal,		     // gradient inputs
		dL_dtransMat,
		dL_dcolor,
		dL_dsh,
		(glm::vec3*)dL_dmean3D,
		(glm::vec2*)dL_dscale,
		(glm::vec4*)dL_drot,
		shs_rest,
		dL_dsh_rest,
		sh_adam), debug)
}
