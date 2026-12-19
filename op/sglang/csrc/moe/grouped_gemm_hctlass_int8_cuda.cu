#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include "utils.h"
#include "hctlass/hctlass_ex.h"

#include "hctlass/half.h"
#include "hctlass/layout/matrix.h"
#include "hctlass/epilogue/thread/scale_type.h"
#include "hcoplib_ops_params_info.hpp"
#include "hcoplib_ops_params_dump.hpp"

using ElementA = int8_t;
using ElementB = int8_t;
using ElementC = hpcc_bfloat16;
using ElementCompute = float;
using ElementOutput = ElementC;
using LayoutA = hctlass::layout::RowMajor;
using LayoutB = hctlass::layout::ColumnMajor;
using LayoutC = hctlass::layout::RowMajor;

using ArchTag = hctlass::arch::Sm80;

hctlass::epilogue::thread::ScaleType::ScaleBiasKind const scale_type =
        hctlass::epilogue::thread::ScaleType::ScaleAvBv;
        // hctlass::epilogue::thread::ScaleType::ScaleAsBv;
        // hctlass::epilogue::thread::ScaleType::ScaleAsBs;
        // hctlass::epilogue::thread::ScaleType::ScaleAvBs;

using hctlassContiguousGroupedGemmOp = hctlassContiguousGroupedGemm<
    ElementA,
    LayoutA,
    ElementB,
    LayoutB,
    ElementC,
    LayoutC,
    ElementCompute,
    ArchTag,
    scale_type
>;

int32_t get_block_size_m(int32_t batch_size, int32_t m, int32_t n, int32_t k)
{
    hctlassContiguousGroupedGemmOp hctlass_op;
    int blocksizeM = hctlass_op.get_blocksize_m(batch_size, m, n, k);
    return blocksizeM;
}

void grouped_gemm_hctlass_kernel_int8(
    torch::Tensor const& a, torch::Tensor const& b, torch::Tensor& c, int32_t batch_size, int32_t m, int32_t n, int32_t k,
    torch::Tensor const& seg_indptr, torch::Tensor const& weight_indices, torch::Tensor const& m_num_tiles_indptr, torch::Tensor const& scale_a, torch::Tensor const& scale_b)
{
    DEBUG_TRACE_PARAMS(a, b, c, batch_size, m, n, k, seg_indptr, weight_indices, m_num_tiles_indptr, scale_a, scale_b);
    DEBUG_DUMP_PARAMS(a, b, c, batch_size, m, n, k, seg_indptr, weight_indices, m_num_tiles_indptr, scale_a, scale_b);
    auto a_ptr = static_cast<ElementA*>(a.data_ptr());
    auto b_ptr = static_cast<ElementB*>(b.data_ptr());
    auto c_ptr = static_cast<ElementC*>(c.data_ptr());
    auto seg_indptr_ptr = seg_indptr.data_ptr<int32_t>();
    auto weight_indices_ptr = weight_indices.data_ptr<int32_t>();
    auto m_num_tiles_indptr_ptr = m_num_tiles_indptr.data_ptr<int32_t>();
    auto scale_a_ptr = static_cast<ElementCompute const*>(scale_a.data_ptr());
    auto scale_b_ptr = static_cast<ElementCompute const*>(scale_b.data_ptr());

    int lda = k;
    int ldb = k;
    int ldc = n;
    hctlassContiguousGroupedGemmOp hctlass_op;
    typename hctlassContiguousGroupedGemmOp::Arguments arguments{
        hctlass::gemm::GemmUniversalMode::kGroupedContiguous,
        {scale_a_ptr, scale_b_ptr},
        {a_ptr, b_ptr, c_ptr, c_ptr, seg_indptr_ptr, weight_indices_ptr, m_num_tiles_indptr_ptr,
         batch_size, m, n, k, lda, ldb, ldc, ldc}
    };
    auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
    hctlass_op(arguments, NULL, stream);
}

