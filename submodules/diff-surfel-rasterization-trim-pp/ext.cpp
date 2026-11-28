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

#include <torch/extension.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
  m.def("set_depth_cap", &SetDepthCap);
  m.def("set_sh_basis", &SetShBasis);   // ★ 2026-11-21 晚 SH 可觀測子空間基底
  m.def("set_depth_cap_grad_mode", &SetDepthCapGradMode);   // ★ 2026-11-13 規格 3 §4-3 只補前面   // ★ 2026-11-11 逐貢獻深度上限
  m.def("set_depth_cap_acc", &SetDepthCapAcc);
  m.def("set_removal_acc", &SetRemovalAcc);
  m.def("thick_c_forward", &ThickCForward);   // ★ 2026-11-29 固定厚度的 C 逐顆在 CUDA 算
  m.def("thick_c_backward", &ThickCBackward);   // ★ 2026-11-29 移除影響 R
  m.def("set_surf_thick", &SetSurfThick);   // ★ 2026-11-29 固定厚度
  m.def("set_surf_tex", &SetSurfTex);   // ★ 2026-11-28 面內亮度漸變   // ★ 2026-11-11 逐顆落在上限後面的 T·α
  m.def("fused_adam", &FusedAdamCUDA);   // ★ 2026-10-19 融合／稀疏 Adam
}