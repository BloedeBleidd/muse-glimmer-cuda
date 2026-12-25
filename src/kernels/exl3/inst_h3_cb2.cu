#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_gemm_kernel.cuh"
#include "exl3_gemm_dispatch.cuh"

namespace mge::exl3 {

Exl3GemmFn g_exl3_h3_cb2_f16[9] = {
    nullptr,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_h3_cb2_f32[9] = {
    nullptr,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_h3_cb2_f32_prerot[9] = {
    nullptr,
    exl3_gemm_prerot_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_prerot_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_prerot_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_prerot_kernel<3, true, true, 2, EXL3_GEMM_SHAPE_4>,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

Exl3MgmFn g_exl3_mgemm_h3_cb2_f16[9] = {
    nullptr,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_mgemm_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3MgmFn g_exl3_mgemm_h3_cb2_f16_prerot[9] = {
    nullptr,
    exl3_mgemm_prerot_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_mgemm_prerot_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_mgemm_prerot_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_mgemm_prerot_kernel<3, true, false, 2, EXL3_GEMM_SHAPE_4>,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

__global__ __launch_bounds__(256, 2)
void exl3_mgemm_h3_mlp_kernel(
    const half* __restrict__ A_had,
    const uint16_t* __restrict__ B0,
    const uint16_t* __restrict__ B1,
    half* __restrict__ C0,
    half* __restrict__ C1,
    int size_m,
    int k,
    int n,
    int* __restrict__ locks
) {
    constexpr int TILESIZE_M = 16;
    constexpr int TILESIZE_N = 512;
    const int j = blockIdx.z;
    exl3_gemm_kernel_inner<3, true, false, 2, 16, 16, 512, 8, 1, false>(
        A_had + j * size_m * k,
        j ? B1 : B0,
        j ? C1 : C0,
        size_m, k, n, locks + j * n / 128, nullptr, n
        EXL3_SLOT_ARGS(j * gridDim.x));
}

Exl3H3MlpFn g_exl3_mgemm_h3_mlp_fn = exl3_mgemm_h3_mlp_kernel;

}
