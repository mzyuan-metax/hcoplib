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

int64_t hctlass_moe_w4a16_gemm_kernel_mnk(int64_t num_valid_tokens, int64_t N, int64_t K, int64_t group)
{
    using ElementA = hpcc_bfloat16;
    using ElementB = uint8_t;
    using ElementC = hpcc_bfloat16;
    using ElementCompute = float;
    using LayoutA = hctlass::layout::RowMajor;
    using LayoutB = hctlass::layout::ColumnMajor;
    using LayoutC = hctlass::layout::RowMajor;

    using ArchTag = hctlass::arch::Sm80;

    using hctlassMoeGemmOp = hctlassMoeGemm<
        ElementA,
        LayoutA,
        ElementB,
        LayoutB,
        ElementC,
        LayoutC,
        ElementCompute,
        ArchTag
    >;
    hctlassMoeGemmOp hctlass_op;
    hctlass::gemm::BatchedGemmCoord problem_size(num_valid_tokens, N, K, group);
    hctlass::gemm::GemmCoord kernel_size;
    int pack_factor = 2;
    int group_size = 64;
    hctlass::Status status = hctlass_op.gemm_kernel_mnk(problem_size, kernel_size, pack_factor, group_size);
    if (status != hctlass::Status::kSuccess) {
        TORCH_CHECK(false, "hctlass_moe_w4a16_gemm_kernel_mnk: failed to find a supported kernel for "
                    "problem_size (m=", num_valid_tokens, ", n=", N, ", k=", K, ", group=", group,
                    "), hctlass status=", static_cast<int>(status));
    }
    return static_cast<int64_t>(kernel_size.m());
}

void hctlass_fused_moe_kernel_w4a16(
    torch::Tensor const& a, torch::Tensor const& b, torch::Tensor& c, torch::Tensor const& b_scales, torch::Tensor const& zp_b,
    torch::Tensor const& moe_weight, torch::Tensor const& token_ids, torch::Tensor const& expert_ids, 
    torch::Tensor const& num_tokens_post_padded, int64_t N, int64_t K, int64_t EM, int64_t num_valid_tokens, int64_t topk, bool mul_routed_weight)
{
    DEBUG_TRACE_PARAMS(a, b, c, b_scales, zp_b, moe_weight, token_ids, expert_ids, num_tokens_post_padded, N, K, EM, num_valid_tokens, topk, mul_routed_weight);
    DEBUG_DUMP_PARAMS(a, b, c, b_scales, zp_b, moe_weight, token_ids, expert_ids, num_tokens_post_padded, N, K, EM, num_valid_tokens, topk, mul_routed_weight);
    using ElementA = hpcc_bfloat16;
    using ElementB = uint8_t;
    using ElementC = hpcc_bfloat16;
    using ElementCompute = float;
    using LayoutA = hctlass::layout::RowMajor;
    using LayoutB = hctlass::layout::ColumnMajor;
    using LayoutC = hctlass::layout::RowMajor;

    using ArchTag = hctlass::arch::Sm80;

    using hctlassMoeGemmOp = hctlassMoeGemm<
        ElementA,
        LayoutA,
        ElementB,
        LayoutB,
        ElementC,
        LayoutC,
        ElementCompute,
        ArchTag
    >;
    int64_t num_experts = b.size(0);

    auto a_ptr = static_cast<ElementA const*>(a.data_ptr());
    auto b_ptr = static_cast<ElementB const*>(b.data_ptr());
    auto c_ptr = static_cast<ElementC*>(c.data_ptr());
    auto scale_b_ptr = static_cast<ElementA*>(b_scales.data_ptr());
    auto zp_b_ptr = static_cast<ElementB*>(zp_b.data_ptr());
    auto moe_weight_ptr = moe_weight.data_ptr<float>();
    auto token_ids_ptr = token_ids.data_ptr<int32_t>();
    auto expert_ids_ptr = expert_ids.data_ptr<int32_t>();
    auto num_tokens_post_padded_ptr = num_tokens_post_padded.data_ptr<int32_t>();

    hctlassMoeGemmOp hctlass_op;
    hctlass::gemm::BatchedGemmCoord problem_size(num_valid_tokens, N, K, num_experts);

    auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
    int pack_factor = 2;
    int group_size = 64;
    // hctlass
    typename hctlassMoeGemmOp::Arguments arguments{
        hctlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        {moe_weight_ptr},
        a_ptr,
        b_ptr,
        c_ptr,
        {token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        static_cast<int32_t>(EM),
        static_cast<int32_t>(topk),
        mul_routed_weight,
        pack_factor,
        group_size,
        scale_b_ptr,
        zp_b_ptr}};
    
    hctlass::Status is_success = hctlass_op(arguments, NULL, stream);
    assert(hctlass::Status::kSuccess == is_success);
}