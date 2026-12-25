#pragma once

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    #define EXL3_SM75 1
#else
    #define EXL3_SM75 0
#endif

#if defined(USE_ROCM)
#define EXL3_SMEM_MAX_DEFAULT (64 * 1024)
#else
#define EXL3_SMEM_MAX_DEFAULT (90 * 1024)
#endif
#define EXL3_SMEM_MAX_SM75    (64 * 1024)
