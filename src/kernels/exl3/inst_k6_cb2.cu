#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_gemm_kernel.cuh"
#include "exl3_gemm_dispatch.cuh"

namespace mge::exl3 {

Exl3GemmFn g_exl3_k6_cb2_f16[9] = {
    nullptr,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<6, false, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_k6_cb2_f32[9] = {
    nullptr,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_k6_cb2_f32_prerot[9] = {
    nullptr,
    exl3_gemm_prerot_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_prerot_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_prerot_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_prerot_kernel<6, false, true, 2, EXL3_GEMM_SHAPE_4>,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

__global__ __launch_bounds__(256, 2)
void exl3_gemm_k6_lm_prerot_kernel(EXL3_GEMM_ARGS) {
    constexpr int TILESIZE_M = 16;
    constexpr int TILESIZE_N = 128;
    (void) suh;
    (void) A_had;
    exl3_gemm_kernel_inner<6, false, true, 2, 16, 16, 128, 8, 1, true>(
        A, B, C, size_m, size_k, size_n, locks, svh, 0 EXL3_SLOT_ARGS(0));
}

Exl3GemmFn g_exl3_k6_lm_prerot_fn = exl3_gemm_k6_lm_prerot_kernel;

}
