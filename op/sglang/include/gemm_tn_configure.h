# pragma once

#include "hctlass/hctlass.h"
#include "hctlass/gemm/device/gemm.h"
#include "hctlass/util/host_tensor.h"
#include "hctlass/util/reference/host/gemm.h"
#include "hctlass/util/reference/host/tensor_compare.h"
#include "hctlass/util/reference/host/tensor_copy.h"
#include "hctlass/util/reference/host/tensor_fill.h"
#include "hctlass/util/tensor_view_io.h"

#include "hctlass/gemm/gemm.h"
#include "hctlass/gemm/kernel/gemm_grouped.h"
#include "hctlass/gemm/kernel/default_gemm_grouped.h"
#include "hctlass/gemm/device/gemm_grouped.h"

#include "hctlass/gemm/kernel/hpcc_gemm_grouped.h"
#include "hctlass/gemm/kernel/hpcc_default_gemm_grouped.h"
#include "hctlass/gemm/device/hpcc_gemm_grouped.h"
#include "hctlass/gemm/device/hpcc_masked_grouped_gemm_adapter.h"

#include "hctlass/gemm/kernel/hpcc_gemm_masked_grouped.h"
#include "hctlass/gemm/kernel/hpcc_default_gemm_masked_grouped.h"
#include "hctlass/epilogue/thread/hpcc_linear_combination_scale.h"

using ColumnMajor = hctlass::layout::ColumnMajor;
using RowMajor = hctlass::layout::RowMajor;

using ElementA = int8_t;
using ElementB = int8_t;
using ElementC = hpcc_bfloat16;
using ElementAccumulator = int32_t;
using ElementCompute = float;
using ElementOutput = ElementC;

// This code section describes whether you want to use tensor cores or regular SIMT cores on GPU SM
using MMAOp = hctlass::arch::OpClassTensorOp;

// This code section describes CUDA SM architecture number
using SmArch = hctlass::arch::Sm80;

// This code section describes the tile size a thread block will compute
using ShapeMMAThreadBlock = hctlass::gemm::GemmShape<128, 128, 256>;
// This code section describes tile size a warp will compute
using ShapeMMAWarp = hctlass::gemm::GemmShape<64, 64, 256>;
// This code section describes the size of MMA op
using ShapeMMAOp = hctlass::gemm::GemmShape<16, 16, 16>;

hctlass::epilogue::thread::ScaleType::ScaleBiasKind const scaleType =
        // hctlass::epilogue::thread::ScaleType::ScaleAvBvBias; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBvBias; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBsBias; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBsBias; // pass
        hctlass::epilogue::thread::ScaleType::ScaleAvBv; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBv; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBs; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBs; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleBiasKind::NoScaleAsBs;  // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBvBiasAzp; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBvBiasAzp; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBsBiasAzp; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBsBiasAzp; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBvBiasAzpPerTorken; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBvBiasAzpPerTorken; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAsBsBiasAzpPerTorken; // pass
        // hctlass::epilogue::thread::ScaleType::ScaleAvBsBiasAzpPerTorken; // pass

using GemmKernel = typename hctlass::gemm::kernel::HpccDefaultMaskedGroupedGemm<
  ElementA,
  RowMajor,
  hctlass::ComplexTransform::kNone,
  16,
  ElementB,
  ColumnMajor,
  hctlass::ComplexTransform::kNone,
  16,
  ElementOutput,
  RowMajor,
  ElementAccumulator,
  hctlass::arch::OpClassTensorOp,
  hctlass::arch::Sm80,
  ShapeMMAThreadBlock,
  ShapeMMAWarp,
  ShapeMMAOp,
  hctlass::epilogue::thread::HpccLinearCombinationScale<
      ElementAccumulator,
      4,
      ElementCompute,
      ElementOutput,
      scaleType>,
  hctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
  4
  >::GemmKernel;

using hctlassGemm = hctlass::gemm::device::HpccMaskedGroupedGemmAdapter<GemmKernel>;
using Gemm = hctlassGemm;