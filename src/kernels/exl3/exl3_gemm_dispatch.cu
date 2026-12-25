#include "exl3_gemm_dispatch.cuh"
#include "igemm_had.cuh"
#include "quant/exl3_devctx.cuh"
#include "quant/exl3_kernel_map.cuh"
#include "util.h"
#include "util.cuh"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace mge::exl3 {

namespace {

constexpr int kActiveShapes[] = {1, 2, 3, 4, 5, 8};

int g_tilesize_m[9] = {0, 16, 16, 16, 16, 32, 0, 0, 32};
int g_tilesize_k[9] = {0, 16, 32, 32, 16, 32, 0, 0, 32};
int g_tilesize_n[9] = {0, 128, 128, 256, 512, 128, 0, 0, 256};
int g_blockdim[9]   = {0, 256, 512, 512, 256, 512, 0, 0, 512};

int g_num_sms = 0;
int g_smem_max = 0;
int g_cc = CC_BLACKWELL;
std::once_flag g_init_flag;

int bitrate_slot(int bits, bool half_k) {
    if (half_k && bits == 3) return 0;
    if (!half_k && bits == 4) return 1;
    if (!half_k && bits == 5) return 2;
    if (!half_k && bits == 6) return 3;
    return -1;
}

int g_gemm_occ[4][2][9] = {};
int g_mgemm_occ[4][9] = {};

Exl3GemmFn lookup_kernel(int bits, bool half_k, bool c_fp32, int shape_idx) {
    if (shape_idx < 1 || shape_idx > 8) return nullptr;
    if (half_k) {
        if (bits == 3) return c_fp32 ? g_exl3_h3_cb2_f32[shape_idx] : g_exl3_h3_cb2_f16[shape_idx];
        return nullptr;
    }
    switch (bits) {
        case 4: return c_fp32 ? g_exl3_k4_cb2_f32[shape_idx] : g_exl3_k4_cb2_f16[shape_idx];
        case 5: return c_fp32 ? g_exl3_k5_cb2_f32[shape_idx] : g_exl3_k5_cb2_f16[shape_idx];
        case 6: return c_fp32 ? g_exl3_k6_cb2_f32[shape_idx] : g_exl3_k6_cb2_f16[shape_idx];
        default: return nullptr;
    }
}

Exl3MgmFn lookup_mgemm_f16_kernel(int bits, bool half_k, int shape_idx) {
    if (shape_idx < 1 || shape_idx > 8) return nullptr;
    if (half_k && bits == 3) return g_exl3_mgemm_h3_cb2_f16[shape_idx];
    if (!half_k && bits == 4) return g_exl3_mgemm_k4_cb2_f16[shape_idx];
    if (!half_k && bits == 5) return g_exl3_mgemm_k5_cb2_f16[shape_idx];
    return nullptr;
}

int select_shape_blackwell(int size_k, int size_n, int eff_k) {
    const bool mod_256 = (size_n % 256 == 0);
    const bool mod_512 = (size_n % 512 == 0);
    if ((eff_k == 4 || eff_k == 2) && size_k <= 2048) return 1;
    if (eff_k >= 7) {
        if (mod_256 && size_n <= 8192) return size_k > 32768 ? 3 : 2;
        if (mod_512 && size_n > 32768) return 4;
        return 2;
    }
    if (mod_256 && size_n <= 4096) return (size_k > 8192 && eff_k >= 3) ? 3 : 2;
    if (mod_512 && size_n > 16384) return 4;
    if (mod_256) return 3;
    return 2;
}

void init_kernel_attrs_for(int bits, bool half_k, bool c_fp32) {
    const int bs = bitrate_slot(bits, half_k);
    for (int s : kActiveShapes) {
        Exl3GemmFn fn = lookup_kernel(bits, half_k, c_fp32, s);
        if (!fn) continue;
        int smem = exl3_gemm_smem_bytes_for_shape(s, bits, half_k, true);
        if (smem > g_smem_max) {
            throw std::runtime_error("EXL3 shape requires more shared memory than device allows");
        }
        cuda_check(cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        cuda_check(cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        int occ = 0;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, reinterpret_cast<const void*>(fn), g_blockdim[s], smem));
        g_gemm_occ[bs][c_fp32 ? 1 : 0][s] = occ;
    }
}

void init_mgemm_attrs_for(int bits, bool half_k) {
    const int bs = bitrate_slot(bits, half_k);
    for (int s : kActiveShapes) {
        Exl3MgmFn fn = lookup_mgemm_f16_kernel(bits, half_k, s);
        if (!fn) continue;
        int smem = exl3_gemm_smem_bytes_for_shape(s, bits, half_k, false);
        if (smem > g_smem_max) {
            throw std::runtime_error("EXL3 mgemm shape requires more shared memory than device allows");
        }
        cuda_check(cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        cuda_check(cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        int occ = 0;
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, reinterpret_cast<const void*>(fn), g_blockdim[s], smem));
        g_mgemm_occ[bs][s] = occ;
    }
}

}

size_t exl3_locks_bytes() {
    return static_cast<size_t>(EXL3_SLOT_OFFSET + EXL3_SLOT_FLOATS) * sizeof(int);
}

void exl3_init(int device) {
    std::call_once(g_init_flag, [device]() {
        cuda_check(cudaSetDevice(device));
        cuda_check(cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, device));
        cuda_check(cudaDeviceGetAttribute(&g_smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, device));
        if (prop.major >= 10) g_cc = CC_BLACKWELL;
        else if (prop.major >= 9) g_cc = CC_HOPPER;
        else if (prop.major >= 8 && prop.minor >= 9) g_cc = CC_ADA;
        else if (prop.major >= 8) g_cc = CC_AMPERE;
        else g_cc = CC_OLD;

        g_smem_max = std::min(g_smem_max, EXL3_SMEM_MAX_DEFAULT);

        init_kernel_attrs_for(3, true, false);
        init_kernel_attrs_for(3, true, true);
        init_kernel_attrs_for(4, false, false);
        init_kernel_attrs_for(4, false, true);
        init_kernel_attrs_for(5, false, false);
        init_kernel_attrs_for(5, false, true);
        init_kernel_attrs_for(6, false, false);
        init_kernel_attrs_for(6, false, true);

        init_mgemm_attrs_for(3, true);
        init_mgemm_attrs_for(4, false);
        init_mgemm_attrs_for(5, false);

        igemm_had_init(device);

        std::printf("[EXL3] initialized device=%d (%s, sm_%d%d, SMs=%d, L2=%d MiB, smem_cap=%d B, locks=%.2f MiB)\n",
                    device, prop.name, prop.major, prop.minor, g_num_sms,
                    prop.l2CacheSize / (1024 * 1024), g_smem_max,
                    static_cast<double>(exl3_locks_bytes()) / (1024.0 * 1024.0));
        std::printf("[EXL3] occ(f16/f32): k4[s1=%d/%d s2=%d/%d s3=%d/%d s4=%d/%d s5=%d/%d s8=%d/%d] k6[s2=%d/%d s5=%d/%d s8=%d/%d] "
                    "mgemm[h3 s4=%d/s5=%d/s8=%d k4 s3=%d/s4=%d/s5=%d/s8=%d k5 s5=%d/s8=%d]\n",
                    g_gemm_occ[1][0][1], g_gemm_occ[1][1][1],
                    g_gemm_occ[1][0][2], g_gemm_occ[1][1][2],
                    g_gemm_occ[1][0][3], g_gemm_occ[1][1][3],
                    g_gemm_occ[1][0][4], g_gemm_occ[1][1][4],
                    g_gemm_occ[1][0][5], g_gemm_occ[1][1][5],
                    g_gemm_occ[1][0][8], g_gemm_occ[1][1][8],
                    g_gemm_occ[3][0][2], g_gemm_occ[3][1][2],
                    g_gemm_occ[3][0][5], g_gemm_occ[3][1][5],
                    g_gemm_occ[3][0][8], g_gemm_occ[3][1][8],
                    g_mgemm_occ[0][4], g_mgemm_occ[0][5], g_mgemm_occ[0][8],
                    g_mgemm_occ[1][3], g_mgemm_occ[1][4], g_mgemm_occ[1][5], g_mgemm_occ[1][8],
                    g_mgemm_occ[2][5], g_mgemm_occ[2][8]);
    });
}

int exl3_gemm_launch(
    const half* A,
    const uint16_t* B,
    void* C,
    int m,
    int k,
    int n,
    int bits,
    bool half_k,
    bool c_fp32,
    const half* suh,
    half* A_had,
    const half* svh,
    int* locks,
    cudaStream_t stream
) {
    if (g_num_sms == 0) exl3_init(0);
    if (m <= 0 || n <= 0) return 0;
    if (k <= 0 || (k % 16) != 0 || (n % 128) != 0) {
        throw std::runtime_error("exl3_gemm_launch: invalid k/n alignment");
    }

    int shape_idx = 0;
    if (m > 16) {
        if ((k % 32) == 0 && (n % 256) == 0) shape_idx = 8;
        else if ((k % 32) == 0 && (n % 128) == 0) shape_idx = 5;
    }
    if (shape_idx == 0) {
        shape_idx = select_shape_blackwell(k, n, bits + (half_k ? 1 : 0));
        if ((k % g_tilesize_k[shape_idx]) != 0 || (n % g_tilesize_n[shape_idx]) != 0) {
            shape_idx = ((k % 32) == 0 && (n % 128) == 0) ? 2 : 1;
        }
    }
    Exl3GemmFn fn = lookup_kernel(bits, half_k, c_fp32, shape_idx);
    if (!fn) {
        throw std::runtime_error("exl3_gemm_launch: unsupported (bits=" + std::to_string(bits) +
                                 ", half_k=" + std::to_string(half_k) + ")");
    }

    const int bs = bitrate_slot(bits, half_k);
    const int smem = exl3_gemm_smem_bytes_for_shape(shape_idx, bits, half_k, true);
    const int block_dim = g_blockdim[shape_idx];
    const int tk = g_tilesize_k[shape_idx];
    const int tn = g_tilesize_n[shape_idx];
    const int occ = g_gemm_occ[bs][c_fp32 ? 1 : 0][shape_idx];
    if (occ < 1) {
        throw std::runtime_error("exl3_gemm_launch: cooperative occupancy is 0");
    }

    const int max_slices = (k / tk) * (n / tn);
    const int coop_max_grid = g_num_sms * occ;
    const int auto_max_grid = (occ >= 2 && (n / tn) >= g_num_sms) ? coop_max_grid : g_num_sms;
    int grid_x = std::max(std::min(max_slices, auto_max_grid), 1);
    if (grid_x < 1 || grid_x > max_slices || grid_x > coop_max_grid) {
        throw std::runtime_error("exl3_gemm_launch: invalid grid_x");
    }
    if (g_tilesize_m[shape_idx] == 16 && m <= EXL3_SLOT_ROWS) {
        while (grid_x > 1 && static_cast<size_t>(grid_x) * EXL3_SLOT_ROWS * tn > EXL3_SLOT_FLOATS) {
            --grid_x;
        }
    }

    void* args[] = {
        (void*)&A,
        (void*)&B,
        (void*)&C,
        (void*)&m,
        (void*)&k,
        (void*)&n,
        (void*)&locks,
        (void*)&suh,
        (void*)&A_had,
        (void*)&svh,
    };

    cuda_check(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(fn),
        dim3(grid_x, 1, 1),
        dim3(block_dim, 1, 1),
        args,
        static_cast<size_t>(smem),
        stream
    ));
    return shape_idx;
}

int exl3_mgemm_f16_launch(
    const half* A,
    const uint16_t** B_list,
    half* C_dummy,
    int m,
    int k,
    int size_n,
    int bits,
    bool half_k,
    const half** suh_list,
    half* A_had,
    const half** svh_list,
    int bszm_out,
    const int* size_n_list,
    void** C_list,
    const int* n_stride_list,
    const int* had_src_list,
    int num_had_src,
    int* locks,
    cudaStream_t stream
) {
    if (g_num_sms == 0) exl3_init(0);
    if (m <= 0 || size_n <= 0 || bszm_out <= 0) return 0;

    int shape_idx = 0;
    if (m > 16) {
        if ((k % 32) == 0 && (size_n % 256) == 0) shape_idx = 8;
        else if ((k % 32) == 0 && (size_n % 128) == 0) shape_idx = 5;
    }
    if (shape_idx <= 0) {
        if (had_src_list) {
            shape_idx = ((size_n % 256) == 0 && (k % 32) == 0) ? 3 : 2;
        } else {
            if ((size_n % 512) == 0 && (k % 16) == 0) shape_idx = 4;
            else if ((size_n % 256) == 0 && (k % 32) == 0) shape_idx = 3;
            else shape_idx = 2;
        }
    }
    if (shape_idx < 1 || shape_idx > 8 || g_tilesize_k[shape_idx] == 0 ||
        (k % g_tilesize_k[shape_idx]) != 0 || (size_n % g_tilesize_n[shape_idx]) != 0) {
        throw std::runtime_error("exl3_mgemm_f16_launch: shape tile does not divide k/size_n");
    }

    Exl3MgmFn fn = lookup_mgemm_f16_kernel(bits, half_k, shape_idx);
    if (!fn) {
        throw std::runtime_error("exl3_mgemm_f16_launch: unsupported bitrate/shape");
    }

    const int bs = bitrate_slot(bits, half_k);
    const int occ = g_mgemm_occ[bs][shape_idx];
    if (occ < 1) {
        throw std::runtime_error("exl3_mgemm_f16_launch: cooperative occupancy is 0");
    }

    const int smem = exl3_gemm_smem_bytes_for_shape(shape_idx, bits, half_k, false);
    const int block_dim = g_blockdim[shape_idx];
    const int tk = g_tilesize_k[shape_idx];
    const int tn = g_tilesize_n[shape_idx];
    const int tiles = std::max((k / tk) * (size_n / tn), 1);

    const int max_grid = g_num_sms * occ;
    int grid_z = std::min({bszm_out, g_num_sms, MAX_BARRIERS});
    int grid_x = std::min(tiles, std::max(max_grid / grid_z, 1));
    while (grid_x * grid_z > max_grid && grid_x > 1) {
        --grid_x;
    }
    if (g_tilesize_m[shape_idx] == 16 && m <= EXL3_SLOT_ROWS) {
        while (grid_x > 1 && static_cast<size_t>(grid_x) * grid_z * EXL3_SLOT_ROWS * tn > EXL3_SLOT_FLOATS) {
            --grid_x;
        }
    }
    if (grid_z * (size_n / 128) > MAX_TILES_C) {
        throw std::runtime_error("exl3_mgemm_f16_launch: lock range exceeds MAX_TILES_C");
    }
    if (grid_x < 1 || grid_z < 1 || grid_x > tiles || grid_x * grid_z > max_grid) {
        throw std::runtime_error("exl3_mgemm_f16_launch: grid exceeds cooperative limit");
    }

    int64_t* b_indices = nullptr;
    half* b_weights = nullptr;
    int bszm_in = 1;
    int min_index = -1;
    int max_index = -1;
    int num_tokens = 1;
    void* c_ptr = static_cast<void*>(C_dummy);

    void* args[] = {
        (void*)&A,
        (void*)&B_list,
        (void*)&c_ptr,
        (void*)&m,
        (void*)&k,
        (void*)&size_n,
        (void*)&locks,
        (void*)&suh_list,
        (void*)&A_had,
        (void*)&svh_list,
        (void*)&b_indices,
        (void*)&b_weights,
        (void*)&bszm_in,
        (void*)&bszm_out,
        (void*)&min_index,
        (void*)&max_index,
        (void*)&num_tokens,
        (void*)&size_n_list,
        (void*)&C_list,
        (void*)&n_stride_list,
        (void*)&had_src_list,
        (void*)&num_had_src,
    };

    cuda_check(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(fn),
        dim3(grid_x, 1, grid_z),
        dim3(block_dim, 1, 1),
        args,
        static_cast<size_t>(smem),
        stream
    ));
    return shape_idx;
}

}
