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

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include "cuda_rasterizer/sh_adam.h"
#include <fstream>
#include <string>
#include <functional>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_INPUT(x)											\
	AT_ASSERTM(x.type().is_cuda(), #x " must be a CUDA tensor")
	// AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
	auto lambda = [&t](size_t N) {
		t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
	};
	return lambda;
}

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
	const torch::Tensor& pix_skip)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
	AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  if (scales.ndimension() != 2 || scales.size(1) != 2) {
	AT_ERROR("scales must have dimensions (num_points, 2)");
  }

  if (rotations.ndimension() != 2 || rotations.size(1) != 4) {
	AT_ERROR("rotations must have dimensions (num_points, 4)");
  }

  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  CHECK_INPUT(background);
  CHECK_INPUT(means3D);
  CHECK_INPUT(colors);
  CHECK_INPUT(opacity);
  CHECK_INPUT(scales);
  CHECK_INPUT(rotations);
  CHECK_INPUT(transMat_precomp);
  CHECK_INPUT(viewmatrix);
  CHECK_INPUT(projmatrix);
  CHECK_INPUT(sh);
  CHECK_INPUT(campos);

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor out_others = torch::full({3+3+2+2, H, W}, 0.0, float_opts);   // ★ 11-11 第 9 個通道＝逐貢獻深度上限的超出量（CAP_OFFSET）、第 10 個＝落後權重（CAPW_OFFSET）
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  // ★ 2026-09-21：逐顆 tile 數（精確的 binning 成本），見 rasterizer.h 的註解
  torch::Tensor tiles = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));

  torch::Tensor transmittance = torch::full({P}, 0.0, float_opts);
  torch::Tensor num_occluder = torch::full({P}, 0, int_opts);

  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
	  }
	  // ★ 2026-10-24 SH 分開存放：sh＝dc (P,1,3)、sh_rest＝其餘 (P,M-1,3)；M 是含 dc 的總係數數
	  const bool split = sh_rest.numel() > 0;
	  if (split) {
		TORCH_CHECK(sh.dim() == 3 && sh.size(1) == 1 && sh_rest.dim() == 3 && sh_rest.size(0) == P && sh.size(0) == P,
		            "SH 分開存放：sh 必須是 (P,1,3)、sh_rest 必須是 (P,M-1,3)");
		TORCH_CHECK(sh.is_contiguous() && sh_rest.is_contiguous(), "SH 分開存放：sh／sh_rest 必須 contiguous");
		TORCH_CHECK(sh_rest.size(2) == 3 || sh_rest.size(2) == 1, "sh_rest 最後一維必須是 3（每色版）或 1（白色秩 1，只限基底模式）");
		M = 1 + sh_rest.size(1);
	  }
	  CudaRasterizer::Rasterizer::setShWhite(split && sh_rest.size(2) == 1);   // ★ 11-29 白色秩 1
	  // ★ 2026-11-05 不計分像素遮罩：uint8、連續、H*W 個（1＝略過）
	  const bool skip = pix_skip.numel() > 0;
	  if (skip) {
		TORCH_CHECK(pix_skip.is_cuda() && pix_skip.scalar_type() == at::kByte && pix_skip.is_contiguous() && pix_skip.numel() == (int64_t)H * W,
		            "pix_skip 必須是 CUDA 上連續的 uint8、元素數 = H*W");
	  }

	  rendered = CudaRasterizer::Rasterizer::forward(
		geomFunc,
		binningFunc,
		imgFunc,
		P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(),
		opacity.contiguous().data<float>(),
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		transMat_precomp.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		pp_shifty,
		prefiltered,
		out_color.contiguous().data<float>(),
		out_others.contiguous().data<float>(),
		transmittance.contiguous().data<float>(),
		num_occluder.contiguous().data<int>(),
		record_transmittance,
		radii.contiguous().data<int>(),
		debug,
		tiles.contiguous().data<int>(),
		exact_conic_aabb,
		lean,
		split ? sh_rest.data_ptr<float>() : nullptr,
		skip ? pix_skip.data_ptr<uint8_t>() : nullptr);
  }
  return std::make_tuple(rendered, out_color, out_others, radii, geomBuffer, binningBuffer, imgBuffer, transmittance, num_occluder, tiles);
}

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
	const torch::Tensor& adam_hp)
{

  CHECK_INPUT(background);
  CHECK_INPUT(means3D);
  CHECK_INPUT(radii);
  CHECK_INPUT(colors);
  CHECK_INPUT(scales);
  CHECK_INPUT(rotations);
  CHECK_INPUT(transMat_precomp);
  CHECK_INPUT(viewmatrix);
  CHECK_INPUT(projmatrix);
  CHECK_INPUT(sh);
  CHECK_INPUT(campos);
  CHECK_INPUT(binningBuffer);
  CHECK_INPUT(imageBuffer);
  CHECK_INPUT(geomBuffer);

  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);

  int M = 0;
  if(sh.size(0) != 0)
  {
	M = sh.size(1);
  }
  // ★ 2026-10-24 SH 分開存放／SH 的 Adam 融進 backward（cuda_rasterizer/sh_adam.h）
  const bool split = sh_rest.numel() > 0;
  const bool fuse_adam = split && adam_hp.numel() > 0;
  ShAdamArgs A{};
  if (split) {
	TORCH_CHECK(sh.dim() == 3 && sh.size(1) == 1 && sh_rest.dim() == 3 && sh_rest.size(0) == P && sh.size(0) == P,
	            "SH 分開存放：sh 必須是 (P,1,3)、sh_rest 必須是 (P,M-1,3)");
	TORCH_CHECK(sh.is_contiguous() && sh_rest.is_contiguous(), "SH 分開存放：sh／sh_rest 必須 contiguous（就地更新要寫回參數本身）");
	TORCH_CHECK(sh_rest.size(2) == 3 || sh_rest.size(2) == 1, "sh_rest 最後一維必須是 3（每色版）或 1（白色秩 1，只限基底模式）");
	M = 1 + sh_rest.size(1);
  }
  CudaRasterizer::Rasterizer::setShWhite(split && sh_rest.size(2) == 1);   // ★ 11-29 白色秩 1
  if (fuse_adam) {
	TORCH_CHECK(adam_hp.numel() == 11 && adam_hp.scalar_type() == at::kFloat && !adam_hp.is_cuda(),
	            "SH Adam：adam_hp 必須是 CPU float32、11 個值（b1, 1-b1, b2, 1-b2, eps, ss_dc, bc2s_dc, ss_rest, bc2s_rest, apply_rest, 驗證）");
	for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&adam_m_dc, &adam_v_dc})
		TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous() && t->numel() == sh.numel(), "SH Adam：dc 的 m／v 形狀不對");
	for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&adam_m_rest, &adam_v_rest})
		TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous() && t->numel() == sh_rest.numel(), "SH Adam：rest 的 m／v 形狀不對");
	const float* h = adam_hp.data_ptr<float>();
	A.m_dc = adam_m_dc.data_ptr<float>(); A.v_dc = adam_v_dc.data_ptr<float>();
	A.m_rest = adam_m_rest.data_ptr<float>(); A.v_rest = adam_v_rest.data_ptr<float>();
	A.b1 = h[0]; A.omb1 = h[1]; A.b2 = h[2]; A.omb2 = h[3]; A.eps = h[4];
	A.ss_dc = h[5]; A.bc2s_dc = h[6]; A.ss_rest = h[7]; A.bc2s_rest = h[8];
	A.apply_rest = h[9] != 0.f ? 1 : 0;
	A.acc_rest = nullptr;
	if (adam_acc_rest.numel() > 0) {
		TORCH_CHECK(adam_acc_rest.is_cuda() && adam_acc_rest.scalar_type() == at::kFloat && adam_acc_rest.is_contiguous()
		            && adam_acc_rest.numel() == sh_rest.numel(), "SH Adam：rest 梯度累加緩衝的形狀不對");
		A.acc_rest = adam_acc_rest.data_ptr<float>();
	}
  }

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_dnormal = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dtransMat = torch::zeros({P, 9}, means3D.options());
  // Adam 融進 backward 時不需要 SH 梯度緩衝（省掉歸零與寫出）；分開存放時分成 dc／rest 兩個
  //   驗證模式（adam_hp 第 10 個值非 0）：融進 Adam 的同時也把梯度寫出來
  const bool adam_dbg = fuse_adam && adam_hp.data_ptr<float>()[10] != 0.f;
  const bool want_sh_grad = !fuse_adam || adam_dbg;
  torch::Tensor dL_dsh = !want_sh_grad ? torch::empty({0}, means3D.options())
                       : torch::zeros({P, split ? 1 : M, 3}, means3D.options());
  torch::Tensor dL_dsh_rest = (split && want_sh_grad) ? torch::zeros({P, M - 1, sh_rest.size(2)}, means3D.options())
                                                      : torch::empty({0}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 2}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());

  if(P != 0)
  {
	  CudaRasterizer::Rasterizer::backward(P, degree, M, R,
	  background.contiguous().data<float>(),
	  W, H,
	  means3D.contiguous().data<float>(),
	  split ? sh.data_ptr<float>() : sh.contiguous().data<float>(),
	  colors.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  transMat_precomp.contiguous().data<float>(),
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  campos.contiguous().data<float>(),
	  tan_fovx,
	  tan_fovy,
	  pp_shifty,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  dL_dout_others.contiguous().data<float>(),
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dnormal.contiguous().data<float>(),
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dtransMat.contiguous().data<float>(),
	  !want_sh_grad ? nullptr : dL_dsh.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  debug,
	  geom_grad,
	  split ? sh_rest.data_ptr<float>() : nullptr,
	  (split && want_sh_grad) ? dL_dsh_rest.data_ptr<float>() : nullptr,
	  fuse_adam ? &A : nullptr);
  }

  return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dtransMat, dL_dsh, dL_dscales, dL_drotations, dL_dsh_rest);
}

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix)
{
  const int P = means3D.size(0);

  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));

  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means3D.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		present.contiguous().data<bool>());
  }

  return present;
}

// ★ 2026-10-19 融合／稀疏 Adam（使用者 10-19「照建議做」；實驗分析 15 §2）
//   為什麼：Adam 佔每步 26%（b6、N 2.34M：增生期 15.3／收割期 13.9 ms），而 torch 2.0.1 的 foreach Adam
//   對全部參數掃約 8 遍（mul／add／mul／addcmul／sqrt／div／add／addcdiv 各一個 kernel＋暫存張量）。
//   torch 內建 fused=True 在 2.0.1 反而慢 2.3~3.2 倍（已關閉的線）=> 自己寫：一個 kernel 一遍，讀 p/g/m/v、寫 p/m/v。
//   算式與運算順序照 torch 2.0.1 _multi_tensor_adam（非 capturable、無 weight decay／amsgrad／maximize）：
//     m = m*b1;  m = m + (1-b1)*g;  v = v*b2;  v = v + (1-b2)*(g*g)
//     d = sqrt(v) / sqrt(bc2) + eps;  p = p + step_size*(m/d)        step_size = -lr/bc1（Python 端以 double 算好）
//   VAR：0＝每個運算各自捨入；1＝a + b*c 收縮成 fma（torch 的 foreach kernel 由 nvcc 預設 --fmad=true 編譯）
//        => 兩種都留著，用 tools/check_lean_render.py adamcheck 找出與 torch 逐位元一致的那個。
//   MASK：mask（N 個 bool）非空 => 稀疏：該列（顆粒）不可見就整列不動（p／m／v 都不更新）
//         ＝ gsplat SelectiveAdam／Taming 3DGS 的做法，但保留 torch 的 bias correction 與逐張量 step 計數。
template <int VAR, bool MASK>
__global__ void fusedAdamCUDA(const int64_t n, const int64_t M,
	float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
	const bool* __restrict__ mask,
	const float b1, const float omb1, const float b2, const float omb2,
	const float eps, const float step_size, const float bc2s)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	if (MASK && !mask[i / M])
		return;
	const float gi = g[i];
	float mi = __fmul_rn(m[i], b1);
	float vi = __fmul_rn(v[i], b2);
	if (VAR == 0) {
		mi = __fadd_rn(mi, __fmul_rn(omb1, gi));
		vi = __fadd_rn(vi, __fmul_rn(omb2, __fmul_rn(gi, gi)));
	} else {
		mi = __fmaf_rn(omb1, gi, mi);
		vi = __fmaf_rn(omb2, __fmul_rn(gi, gi), vi);     // torch addcmul＝self + value*(t1*t2)
	}
	const float d = __fadd_rn(__fdiv_rn(__fsqrt_rn(vi), bc2s), eps);
	const float q = __fdiv_rn(mi, d);
	p[i] = (VAR == 0) ? __fadd_rn(p[i], __fmul_rn(step_size, q)) : __fmaf_rn(step_size, q, p[i]);
	m[i] = mi;
	v[i] = vi;
}

void FusedAdamCUDA(
	torch::Tensor& param, const torch::Tensor& grad, torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
	const torch::Tensor& mask,
	const float b1, const float omb1, const float b2, const float omb2,
	const float eps, const float step_size, const float bc2s, const int variant)
{
	for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&param, &grad, &exp_avg, &exp_avg_sq}) {
		TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous(),
		            "fused_adam：p/g/m/v 必須是 contiguous 的 CUDA float32");
		TORCH_CHECK(t->numel() == param.numel(), "fused_adam：p/g/m/v 元素數不同");
	}
	const int64_t n = param.numel();
	if (n == 0)
		return;
	const bool use_mask = mask.numel() > 0;
	int64_t M = 1;
	if (use_mask) {
		TORCH_CHECK(mask.is_cuda() && mask.scalar_type() == at::kBool && mask.is_contiguous(), "fused_adam：mask 必須是 contiguous 的 CUDA bool");
		TORCH_CHECK(param.dim() >= 1 && param.size(0) == mask.numel(), "fused_adam：mask 長度必須等於參數第 0 維（顆數）");
		M = n / mask.numel();
	}
	const int threads = 256;
	const int64_t blocks = (n + threads - 1) / threads;
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	float* p = param.data_ptr<float>();
	const float* g = grad.data_ptr<float>();
	float* m = exp_avg.data_ptr<float>();
	float* v = exp_avg_sq.data_ptr<float>();
	const bool* k = use_mask ? mask.data_ptr<bool>() : nullptr;
#define FADAM_L(VV, MM) fusedAdamCUDA<VV, MM><<<blocks, threads, 0, stream>>>(n, M, p, g, m, v, k, b1, omb1, b2, omb2, eps, step_size, bc2s)
	if (variant == 0) { if (use_mask) FADAM_L(0, true); else FADAM_L(0, false); }
	else              { if (use_mask) FADAM_L(1, true); else FADAM_L(1, false); }
#undef FADAM_L
	C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ★ 2026-11-11 逐像素深度上限圖（auxiliary.h CAP_OFFSET）：cap＝CUDA 上連續的 float32、元素數＝H*W（1／((1+margin)·z_先驗)，0＝不設上限）；
//   空張量＝清掉。只存裝置端指標 => 呼叫端要自己讓張量活到 forward／backward 結束（Python 的 autograd Function 在呼叫前後設定與清掉）。
void SetDepthCap(const torch::Tensor& cap)
{
	if (cap.numel() > 0) {
		TORCH_CHECK(cap.is_cuda() && cap.scalar_type() == at::kFloat && cap.is_contiguous(), "depth_cap 必須是 CUDA 上連續的 float32");
		CudaRasterizer::Rasterizer::setDepthCap(cap.data_ptr<float>(), (int)cap.numel());
	} else {
		CudaRasterizer::Rasterizer::setDepthCap(nullptr, 0);
	}
}

// ★ 2026-11-21 晚 SH 可觀測子空間基底（紀錄/實驗分析/40）：U＝CPU 或 CUDA 上的 float32 [15, K]（K＝1..15），空張量＝關。
//   開著時 shs_rest 必須是 [P, K, 3]（K 個基底係數），光柵器在 forward 展開成 15 個、backward 把梯度乘 U^T 縮回 K 個。
void SetShBasis(const torch::Tensor& U)
{
	if (U.numel() == 0) { CudaRasterizer::Rasterizer::setShBasis(nullptr, 0); return; }
	TORCH_CHECK(U.dim() == 2 && U.size(0) == 15 && U.size(1) >= 1 && U.size(1) <= 15 && U.scalar_type() == at::kFloat, "sh_basis：U 必須是 float32 [15, K]、K = 1..15");
	torch::Tensor Uc = U.to(torch::kCPU).contiguous();
	float host[225];
	for (int i = 0; i < 225; i++) host[i] = 0.f;
	const int K = (int)U.size(1);
	const float* src = Uc.data_ptr<float>();
	for (int l = 0; l < 15; l++)
		for (int j = 0; j < K; j++)
			host[l * 15 + j] = src[l * K + j];
	CudaRasterizer::Rasterizer::setShBasis(host, K);
}

// ★ 2026-11-13 規格 3 §4-3（使用者 11-13「只補前面作」）：上限 B 的梯度模式。0＝現狀；3＝只補前面（後面的貢獻收不到 B 的梯度、前面的只經由 α）。
void SetDepthCapGradMode(int mode)
{
	TORCH_CHECK(mode == 0 || mode == 3, "depth_cap_grad_mode 只支援 0（現狀）與 3（只補前面）");
	CudaRasterizer::Rasterizer::setDepthCapGradMode(mode);
}


// ★ 2026-11-28 面內亮度漸變（forward.cu g_tex／backward.cu g_tex_b、g_dtex_b）：tex＝CUDA 上連續 float32 [P, 2]；
//   dtex＝同形狀（backward 前歸零、累加 dL/dg；forward 時可給空張量）；tex 空張量＝關。
// ★ 2026-11-29 固定厚度（forward.cu g_thk／backward.cu g_thk_b）：thk＝CUDA 上連續 float32 [P, 4]（Cu, Cv, Cw, s_w）；
//   dthk＝同形狀（backward 前歸零；forward 時可給空張量）；ext＝[P, 2]（forward 的 preprocess 寫、backward 讀；兩次要同一個張量）。thk 空張量＝關。
// ★ 2026-11-29 移除影響 R（backward.cu g_racc_b）：racc＝CUDA 上連續 float32 [P]（呼叫端歸零、跨步累加）；空張量＝關。
void SetRemovalAcc(const torch::Tensor& racc)
{
	if (racc.numel() == 0) { CudaRasterizer::Rasterizer::setRemovalAcc(nullptr); return; }
	TORCH_CHECK(racc.is_cuda() && racc.scalar_type() == at::kFloat && racc.is_contiguous() && racc.dim() == 1,
	            "removal_acc 必須是 CUDA 上連續的 float32 [P]");
	CudaRasterizer::Rasterizer::setRemovalAcc(racc.data_ptr<float>());
}

void SetSurfThick(const torch::Tensor& thk, const torch::Tensor& dthk, const torch::Tensor& ext)
{
	if (thk.numel() == 0) { CudaRasterizer::Rasterizer::setSurfThick(nullptr, nullptr, nullptr); return; }
	TORCH_CHECK(thk.is_cuda() && thk.scalar_type() == at::kFloat && thk.is_contiguous() && thk.dim() == 2 && thk.size(1) == 4,
	            "surf_thick 必須是 CUDA 上連續的 float32 [P, 4]");
	TORCH_CHECK(ext.is_cuda() && ext.scalar_type() == at::kFloat && ext.is_contiguous() && ext.numel() == thk.size(0) * 2,
	            "surf_thick 的外擴緩衝必須是 CUDA 上連續的 float32 [P, 2]");
	float* d = nullptr;
	if (dthk.numel() > 0) {
		TORCH_CHECK(dthk.is_cuda() && dthk.scalar_type() == at::kFloat && dthk.is_contiguous() && dthk.numel() == thk.numel(),
		            "surf_thick 的梯度緩衝必須和 thk 同形狀、CUDA 上連續的 float32");
		d = dthk.data_ptr<float>();
	}
	CudaRasterizer::Rasterizer::setSurfThick(thk.data_ptr<float>(), d, ext.data_ptr<float>());
}

void SetSurfTex(const torch::Tensor& tex, const torch::Tensor& dtex)
{
	if (tex.numel() == 0) { CudaRasterizer::Rasterizer::setSurfTex(nullptr, nullptr); return; }
	TORCH_CHECK(tex.is_cuda() && tex.scalar_type() == at::kFloat && tex.is_contiguous() && tex.dim() == 2 && tex.size(1) == 2,
	            "surf_tex 必須是 CUDA 上連續的 float32 [P, 2]");
	float* d = nullptr;
	if (dtex.numel() > 0) {
		TORCH_CHECK(dtex.is_cuda() && dtex.scalar_type() == at::kFloat && dtex.is_contiguous() && dtex.numel() == tex.numel(),
		            "surf_tex 的梯度緩衝必須和 tex 同形狀、CUDA 上連續的 float32");
		d = dtex.data_ptr<float>();
	}
	CudaRasterizer::Rasterizer::setSurfTex(tex.data_ptr<float>(), d);
}

// ★ 2026-11-11 逐顆累加（forward.cu g_cacc_*）：bh／tot＝CUDA 上連續的 float32、元素數＝顆數 P（呼叫端歸零、自己保證活到 forward 結束）；空張量＝清掉。
void SetDepthCapAcc(const torch::Tensor& bh, const torch::Tensor& tot)
{
	if (bh.numel() > 0) {
		TORCH_CHECK(bh.is_cuda() && tot.is_cuda() && bh.scalar_type() == at::kFloat && tot.scalar_type() == at::kFloat
		            && bh.is_contiguous() && tot.is_contiguous() && bh.numel() == tot.numel(), "depth_cap_acc 必須是兩個等長、CUDA 上連續的 float32");
		CudaRasterizer::Rasterizer::setDepthCapAcc(bh.data_ptr<float>(), tot.data_ptr<float>());
	} else {
		CudaRasterizer::Rasterizer::setDepthCapAcc(nullptr, nullptr);
	}
}

// ★ 2026-11-29 固定厚度的 C＝(Cu, Cv, Cw, s_w) 改在 CUDA 逐顆算（原本 Python 的 build_rotation＋einsum＋autograd 一步 ~40 ms，比光柵化還貴）。
//   q＝(w, x, y, z) 先正規化；R 的欄＝t_u, t_v, n（與光柵器 quat_to_rotmat 同一套）；off = cam − mu；a = R^T off；
//   Cu = a_u/s_u、Cv = a_v/s_v、Cw = a_n/s_w、s_w = ratio·min(s_u, s_v)（ratio ≤ 0 => s_w = 0、Cw = 0＝這顆沒有厚度）。
//   backward：dL/da = (gu/s_u, gv/s_v, gw/s_w)；dL/dmu = −R·dL/da；dL/ds 走商與 min；dL/dR 的欄 = dL/da_k·off => 四元數 VJP
//   （對正規化後的分量，同 backward.cu 的 quat_to_rotmat_vjp；外面模型的 normalize 再投影）。
__device__ __forceinline__ void thkRot(const float4 q0, float& w, float& x, float& y, float& z, float R[3][3])
{
	const float s = rsqrtf(q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w);
	w = q0.x * s; x = q0.y * s; y = q0.z * s; z = q0.w * s;
	// R[c][r]＝第 c 欄第 r 列（欄 0＝t_u）
	R[0][0] = 1.f - 2.f * (y * y + z * z); R[0][1] = 2.f * (x * y + w * z); R[0][2] = 2.f * (x * z - w * y);
	R[1][0] = 2.f * (x * y - w * z); R[1][1] = 1.f - 2.f * (x * x + z * z); R[1][2] = 2.f * (y * z + w * x);
	R[2][0] = 2.f * (x * z + w * y); R[2][1] = 2.f * (y * z - w * x); R[2][2] = 1.f - 2.f * (x * x + y * y);
}

__global__ void thickCForwardCUDA(int P, const float* __restrict__ means, const float* __restrict__ scales, int sdim, const float* __restrict__ rots,
	const float cx, const float cy, const float cz, const float* __restrict__ ratio, const float ratio_s, float* __restrict__ C)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= P) return;
	float w, x, y, z, R[3][3];
	thkRot(make_float4(rots[4 * i], rots[4 * i + 1], rots[4 * i + 2], rots[4 * i + 3]), w, x, y, z, R);
	const float o0 = cx - means[3 * i], o1 = cy - means[3 * i + 1], o2 = cz - means[3 * i + 2];
	const float au = R[0][0] * o0 + R[0][1] * o1 + R[0][2] * o2;
	const float av = R[1][0] * o0 + R[1][1] * o1 + R[1][2] * o2;
	const float an = R[2][0] * o0 + R[2][1] * o1 + R[2][2] * o2;
	const float su = scales[sdim * i], sv = scales[sdim * i + 1];
	const float r = ratio != nullptr ? ratio[i] : ratio_s;
	const float sw = r > 0.f ? r * fminf(su, sv) : 0.f;
	C[4 * i] = au / su; C[4 * i + 1] = av / sv; C[4 * i + 2] = sw > 0.f ? an / sw : 0.f; C[4 * i + 3] = sw;
}

__global__ void thickCBackwardCUDA(int P, const float* __restrict__ means, const float* __restrict__ scales, int sdim, const float* __restrict__ rots,
	const float cx, const float cy, const float cz, const float* __restrict__ ratio, const float ratio_s, const float* __restrict__ dC,
	float* __restrict__ dmeans, float* __restrict__ dscales, float* __restrict__ drots)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= P) return;
	float w, x, y, z, R[3][3];
	thkRot(make_float4(rots[4 * i], rots[4 * i + 1], rots[4 * i + 2], rots[4 * i + 3]), w, x, y, z, R);
	const float o[3] = {cx - means[3 * i], cy - means[3 * i + 1], cz - means[3 * i + 2]};
	const float au = R[0][0] * o[0] + R[0][1] * o[1] + R[0][2] * o[2];
	const float av = R[1][0] * o[0] + R[1][1] * o[1] + R[1][2] * o[2];
	const float an = R[2][0] * o[0] + R[2][1] * o[1] + R[2][2] * o[2];
	const float su = scales[sdim * i], sv = scales[sdim * i + 1];
	const float r = ratio != nullptr ? ratio[i] : ratio_s;
	const float m = fminf(su, sv);
	const float sw = r > 0.f ? r * m : 0.f;
	const float gu = dC[4 * i], gv = dC[4 * i + 1], gw = sw > 0.f ? dC[4 * i + 2] : 0.f;
	const float ga[3] = {gu / su, gv / sv, sw > 0.f ? gw / sw : 0.f};
	for (int k = 0; k < 3; k++)
		dmeans[3 * i + k] = -(R[0][k] * ga[0] + R[1][k] * ga[1] + R[2][k] * ga[2]);
	float dsu = -gu * (au / su) / su, dsv = -gv * (av / sv) / sv;
	if (sw > 0.f) {
		const float dm = -gw * (an / sw) / m;
		if (su <= sv) dsu += dm; else dsv += dm;
	}
	dscales[sdim * i] = dsu; dscales[sdim * i + 1] = dsv;
	for (int k = 2; k < sdim; k++) dscales[sdim * i + k] = 0.f;
	// v[c][r] = dL/dR_{r,c} = ga[c]·o[r]（欄 c）；四元數 VJP（同 auxiliary.h quat_to_rotmat_vjp；w 在第 0 個）
	float v[3][3];
	for (int c = 0; c < 3; c++) for (int rr = 0; rr < 3; rr++) v[c][rr] = ga[c] * o[rr];
	drots[4 * i]     = 2.f * (x * (v[1][2] - v[2][1]) + y * (v[2][0] - v[0][2]) + z * (v[0][1] - v[1][0]));
	drots[4 * i + 1] = 2.f * (-2.f * x * (v[1][1] + v[2][2]) + y * (v[0][1] + v[1][0]) + z * (v[0][2] + v[2][0]) + w * (v[1][2] - v[2][1]));
	drots[4 * i + 2] = 2.f * (x * (v[0][1] + v[1][0]) - 2.f * y * (v[0][0] + v[2][2]) + z * (v[1][2] + v[2][1]) + w * (v[2][0] - v[0][2]));
	drots[4 * i + 3] = 2.f * (x * (v[0][2] + v[2][0]) + y * (v[1][2] + v[2][1]) - 2.f * z * (v[0][0] + v[1][1]) + w * (v[0][1] - v[1][0]));
}

torch::Tensor ThickCForward(const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& rots, const torch::Tensor& campos,
	const torch::Tensor& ratio, double ratio_s)
{
	const int P = means.size(0);
	auto C = torch::empty({P, 4}, means.options());
	auto cp = campos.to(torch::kCPU).to(torch::kFloat);
	if (P > 0)
		thickCForwardCUDA<<<(P + 255) / 256, 256>>>(P, means.contiguous().data_ptr<float>(), scales.contiguous().data_ptr<float>(), scales.size(1),
			rots.contiguous().data_ptr<float>(), cp[0].item<float>(), cp[1].item<float>(), cp[2].item<float>(),
			ratio.numel() > 0 ? ratio.contiguous().data_ptr<float>() : nullptr, (float)ratio_s, C.data_ptr<float>());
	return C;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ThickCBackward(const torch::Tensor& means, const torch::Tensor& scales, const torch::Tensor& rots,
	const torch::Tensor& campos, const torch::Tensor& ratio, double ratio_s, const torch::Tensor& dC)
{
	const int P = means.size(0);
	auto dm = torch::zeros_like(means), ds = torch::zeros_like(scales), dq = torch::zeros_like(rots);
	auto cp = campos.to(torch::kCPU).to(torch::kFloat);
	if (P > 0)
		thickCBackwardCUDA<<<(P + 255) / 256, 256>>>(P, means.contiguous().data_ptr<float>(), scales.contiguous().data_ptr<float>(), scales.size(1),
			rots.contiguous().data_ptr<float>(), cp[0].item<float>(), cp[1].item<float>(), cp[2].item<float>(),
			ratio.numel() > 0 ? ratio.contiguous().data_ptr<float>() : nullptr, (float)ratio_s, dC.contiguous().data_ptr<float>(),
			dm.data_ptr<float>(), ds.data_ptr<float>(), dq.data_ptr<float>());
	return std::make_tuple(dm, ds, dq);
}
