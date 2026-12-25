#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_gemm_kernel.cuh"
#include "exl3_gemm_dispatch.cuh"

namespace mge::exl3 {

Exl3GemmFn g_exl3_k5_cb2_f16[9] = {
    nullptr,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_k5_cb2_f32[9] = {
    nullptr,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_k5_cb2_f32_prerot[9] = {
    nullptr,
    exl3_gemm_prerot_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_prerot_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_prerot_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_prerot_kernel<5, false, true, 2, EXL3_GEMM_SHAPE_4>,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

Exl3MgmFn g_exl3_mgemm_k5_cb2_f16[9] = {
    nullptr,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_mgemm_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3MgmFn g_exl3_mgemm_k5_cb2_f16_prerot[9] = {
    nullptr,
    exl3_mgemm_prerot_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_mgemm_prerot_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_mgemm_prerot_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_mgemm_prerot_kernel<5, false, false, 2, EXL3_GEMM_SHAPE_4>,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

__global__ __launch_bounds__(256, 2)
void exl3_gemm_k5_fast_prerot_kernel(EXL3_GEMM_ARGS) {
    constexpr int TILESIZE_M = 16;
    constexpr int TILESIZE_N = 256;
    (void) suh;
    (void) A_had;
    exl3_gemm_kernel_inner<5, false, true, 2, 16, 16, 256, 6, 2, true>(
        A, B, C, size_m, size_k, size_n, locks, svh, 0 EXL3_SLOT_ARGS(0));
}

__global__ __launch_bounds__(256, 2)
void exl3_mgemm_k5_fast_prerot_kernel(EXL3_MGEMM_ARGS) {
    exl3_mgemm_dense_body<5, false, false, 2, 16, 16, 256, 6, 1, true, true>(
        A, B_list, C, size_m, size_k, size_n, locks, suh_list, A_had, svh_list,
        B_indices, B_weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
        size_n_list, C_list, n_stride_list, had_src_list, num_had_src);
}

Exl3GemmFn g_exl3_k5_fast_prerot_fn = exl3_gemm_k5_fast_prerot_kernel;
Exl3MgmFn g_exl3_mgemm_k5_fast_prerot_fn = exl3_mgemm_k5_fast_prerot_kernel;

}
