#pragma once

#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_gemm_inner_rdna.cuh"
#else
    #include "exl3_gemm_inner.cuh"
#endif
#include "exl3_devctx.cuh"

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ > 890)
    #define EXL3_SLOT_ARGS(base) \
        , (TILESIZE_M == 16 && size_m <= EXL3_SLOT_ROWS \
           && (size_t) gridDim.x * gridDim.z * (EXL3_SLOT_ROWS * TILESIZE_N) <= EXL3_SLOT_FLOATS) \
              ? (float*) (locks + EXL3_SLOT_OFFSET) : nullptr \
        , (base)
#else
    #define EXL3_SLOT_ARGS(base)
#endif

#if defined(USE_ROCM)
    #define EXL3_GRID_SYNC() group_barrier(0, gridDim.x * gridDim.y * gridDim.z, locks + EXL3_GRID_BARRIER_OFFSET)
#else
    #define EXL3_GRID_SYNC() grid.sync()
#endif

template<EXL3_GEMM_T_ARGS>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * TILESIZE_K / 16)
void exl3_gemm_kernel(EXL3_GEMM_ARGS)
{
    auto grid = cg::this_grid();

    {
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for(; this_warp < total_warps; this_warp += warps_grid)
            had_hf_r_128_inner<true, false>
            (
                A + this_warp * 128,
                A_had + this_warp * 128,
                suh + (this_warp * 128) % size_k,
                0.088388347648f
            );

        EXL3_GRID_SYNC();
        A = A_had;
    }

    int size_m_ = size_m;
    const half* A_ = A;
    void* C_ = C;

    while (size_m_ > 0)
    {
        exl3_gemm_kernel_inner
        <bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES, true>
        (A_, B, C_, MIN(size_m_, TILESIZE_M), size_k, size_n, locks, svh, 0 EXL3_SLOT_ARGS(0));

        A_ += TILESIZE_M * size_k;
        if constexpr (c_fp32) C_ = (void*) (((float*) C_) + TILESIZE_M * size_n);
        else                  C_ = (void*) (((half*) C_) + TILESIZE_M * size_n);
        size_m_ -= TILESIZE_M;

        if (size_m_ > 0)
            EXL3_GRID_SYNC();
    }

}

template<EXL3_GEMM_T_ARGS>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * TILESIZE_K / 16)
void exl3_gemm_prerot_kernel(EXL3_GEMM_ARGS)
{
    auto grid = cg::this_grid();

    int size_m_ = size_m;
    const half* A_ = A;
    void* C_ = C;

    while (size_m_ > 0)
    {
        exl3_gemm_kernel_inner
        <bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES, true>
        (A_, B, C_, MIN(size_m_, TILESIZE_M), size_k, size_n, locks, svh, 0 EXL3_SLOT_ARGS(0));

        A_ += TILESIZE_M * size_k;
        if constexpr (c_fp32) C_ = (void*) (((float*) C_) + TILESIZE_M * size_n);
        else                  C_ = (void*) (((half*) C_) + TILESIZE_M * size_n);
        size_m_ -= TILESIZE_M;

        if (size_m_ > 0)
            EXL3_GRID_SYNC();
    }
}

template<EXL3_GEMM_T_ARGS, bool PRE_ROTATED, bool SHMEM_OUT_HAD = true>
__device__ __forceinline__
void exl3_mgemm_dense_body(EXL3_MGEMM_ARGS)
{
    (void) B_indices;
    (void) B_weights;
    (void) bszm_in;
    (void) min_index;
    (void) max_index;
    (void) num_tokens;

    const int bszm = bszm_out;
    auto grid = cg::this_grid();

    #if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ > 890)) || defined(USE_ROCM)
        int* barrier_counters_sense = locks + BARRIER_LOCKS_OFFSET;
    #endif

    if constexpr (!PRE_ROTATED)
    {
        if (had_src_list)
        {
            int total_warps = size_m * size_k / 128;
            int warps_grid = gridDim.x * gridDim.z * blockDim.x / 32;
            int this_warp = threadIdx.x / 32 + blockDim.x / 32 * (blockIdx.x + gridDim.x * blockIdx.z);
            for (; this_warp < num_had_src * total_warps; this_warp += warps_grid)
            {
                int src = this_warp / total_warps;
                int w = this_warp - src * total_warps;
                had_hf_r_128_inner<true, false>
                (
                    A + w * 128,
                    A_had + src * size_m * size_k + w * 128,
                    suh_list[src] + (w * 128) % size_k,
                    0.088388347648f
                );
            }
            EXL3_GRID_SYNC();
        }
    }

    for (int i = 0; i < bszm; i += gridDim.z)
    {
        int j = i + blockIdx.z;
        int mat_index = -1;
        const uint16_t* B = nullptr;
        if (j >= bszm) j = -1;
        else
        {
            mat_index = j;
            B = B_list[mat_index];
        }

        if constexpr (!PRE_ROTATED)
        {
            if (B && !had_src_list)
            {
                int total_warps = size_m * size_k / 128;
                int warps_grid = gridDim.x * blockDim.x / 32;
                int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

                const half* suh = suh_list[mat_index];
                half* A_had_ = A_had + j * size_m * size_k;

                for (; this_warp < total_warps; this_warp += warps_grid)
                    had_hf_r_128_inner<true, false>
                    (
                        A + this_warp * 128,
                        A_had_ + this_warp * 128,
                        suh + (this_warp * 128) % size_k,
                        0.088388347648f
                    );
            }

            if (!had_src_list)
            {
                #if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ > 890)) || defined(USE_ROCM)
                    group_barrier(blockIdx.z, gridDim.x, barrier_counters_sense);
                #else
                    EXL3_GRID_SYNC();
                #endif
            }
        }

        int n_j = (size_n_list && mat_index >= 0) ? size_n_list[mat_index] : size_n;
        int n_stride_j = (n_stride_list && mat_index >= 0) ? n_stride_list[mat_index] : n_j;
        int size_m_ = size_m;
        half* A_ = A_had + ((had_src_list && mat_index >= 0) ? had_src_list[mat_index] : j) * size_m * size_k;
        void* C_;
        if (C_list && mat_index >= 0) C_ = C_list[mat_index];
        else if constexpr (c_fp32) C_ = (void*) (((float*) C) + j * size_m * size_n);
        else                       C_ = (void*) (((half*) C) + j * size_m * size_n);

        while (size_m_ > 0)
        {
            if (B)
            {
                int lock_offs = blockIdx.z * size_n / 128;

                exl3_gemm_kernel_inner
                <bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES, SHMEM_OUT_HAD>
                (A_, B, C_, MIN(size_m_, TILESIZE_M), size_k, n_j, locks + lock_offs,
                 SHMEM_OUT_HAD ? svh_list[mat_index] : nullptr, n_stride_j EXL3_SLOT_ARGS(blockIdx.z * gridDim.x));
            }

            A_ += TILESIZE_M * size_k;
            if constexpr (c_fp32) C_ = (void*) (((float*) C_) + TILESIZE_M * n_stride_j);
            else                  C_ = (void*) (((half*) C_) + TILESIZE_M * n_stride_j);
            size_m_ -= TILESIZE_M;

            if (size_m_ > 0 || (i + gridDim.z < bszm))
            {
                #if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ > 890)) || defined(USE_ROCM)
                    group_barrier(blockIdx.z, gridDim.x, barrier_counters_sense);
                #else
                    EXL3_GRID_SYNC();
                #endif
            }
        }
    }
}

template<EXL3_GEMM_T_ARGS>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * TILESIZE_K / 16)
void exl3_mgemm_kernel(EXL3_MGEMM_ARGS)
{
    exl3_mgemm_dense_body<bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES, false, true>(
        A, B_list, C, size_m, size_k, size_n, locks, suh_list, A_had, svh_list,
        B_indices, B_weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
        size_n_list, C_list, n_stride_list, had_src_list, num_had_src);
}

template<EXL3_GEMM_T_ARGS>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * TILESIZE_K / 16)
void exl3_mgemm_prerot_kernel(EXL3_MGEMM_ARGS)
{
    exl3_mgemm_dense_body<bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES, true, true>(
        A, B_list, C, size_m, size_k, size_n, locks, suh_list, A_had, svh_list,
        B_indices, B_weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
        size_n_list, C_list, n_stride_list, had_src_list, num_had_src);
}
