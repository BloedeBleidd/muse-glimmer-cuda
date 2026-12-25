#pragma once

#include <cstdint>

namespace mge {

constexpr int kMaxUbatch = 512;
constexpr int kMaxSpecRows = 24;

struct alignas(16) DeviceStepParams {
    int32_t m = 1;
    int32_t committed_len = 0;
    int32_t sliding_window = 2048;
    int32_t lora_row_start = -1;
    int32_t use_in_flight_kv = 0;
    int32_t commit_count = 0;
    int32_t pad0 = 0;
    int32_t pad1 = 0;
    int32_t pos[kMaxUbatch];
    uint32_t batch_mask[kMaxSpecRows];
    int32_t commit_src_row[kMaxSpecRows];
    int32_t commit_dst_pos[kMaxSpecRows];
};

static_assert(sizeof(DeviceStepParams) <= 4096, "DeviceStepParams must fit in a single <4KB async copy");

}
