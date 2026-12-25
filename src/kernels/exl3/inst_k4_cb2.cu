#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_gemm_kernel.cuh"
#include "exl3_gemm_dispatch.cuh"

namespace mge::exl3 {

Exl3GemmFn g_exl3_k4_cb2_f16[9] = {
    nullptr,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3GemmFn g_exl3_k4_cb2_f32[9] = {
    nullptr,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_1>,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_2>,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_3>,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_4>,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_gemm_kernel<4, false, true, 2, EXL3_GEMM_SHAPE_8>,
};

Exl3MgmFn g_exl3_mgemm_k4_cb2_f16[9] = {
    nullptr,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_1>,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_2>,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_3>,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_4>,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_5>,
    nullptr,
    nullptr,
    exl3_mgemm_kernel<4, false, false, 2, EXL3_GEMM_SHAPE_8>,
};

}
