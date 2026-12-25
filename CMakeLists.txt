cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES 120a-real CACHE STRING "CUDA architectures")

project(muse_glimmer_server VERSION 1.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_path(PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
find_library(PCRE2_8_LIBRARY pcre2-8 REQUIRED)

set(EXL3_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/exl3)

set(EXL3_SOURCES
    ${EXL3_DIR}/inst_h3_cb2.cu
    ${EXL3_DIR}/inst_k4_cb2.cu
    ${EXL3_DIR}/inst_k5_cb2.cu
    ${EXL3_DIR}/inst_k6_cb2.cu
    ${EXL3_DIR}/igemm_had.cu
    ${EXL3_DIR}/exl3_gemm_dispatch.cu
)

set(EXL3_CUDA_FLAGS
    "-O3;--use_fast_math;--extra-device-vectorization;-Xcompiler=-O3,-march=znver4,-mtune=znver4,-fno-plt;-Xcudafe=--diag_suppress=177;-Xcudafe=--diag_suppress=20012"
)
set_source_files_properties(${EXL3_SOURCES} PROPERTIES COMPILE_OPTIONS "${EXL3_CUDA_FLAGS}")

set(EXACT_CUDA_SOURCES
    src/kernels/ops.cu
    src/kernels/kv_cache.cu
    src/kernels/solospec_lora.cu
)
set_source_files_properties(${EXACT_CUDA_SOURCES} PROPERTIES COMPILE_OPTIONS "-O3;--extra-device-vectorization;-Xcompiler=-O3,-march=znver4,-mtune=znver4,-fno-plt")

set(ATTN_CUDA_SOURCES
    src/kernels/attention_prefill.cu
    src/kernels/attention_decode.cu
)
set_source_files_properties(${ATTN_CUDA_SOURCES} PROPERTIES COMPILE_OPTIONS "-O3;--ftz=true;--extra-device-vectorization;-Xcompiler=-O3,-march=znver4,-mtune=znver4,-fno-plt")

set(LLAMA_CPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
set(LLAMA_CPU_BUILD ${LLAMA_CPP_DIR}/build-cpu)

set(MTMD_STATIC_LIBS
    ${LLAMA_CPU_BUILD}/tools/mtmd/libmtmd.a
    ${LLAMA_CPU_BUILD}/src/libllama.a
    ${LLAMA_CPU_BUILD}/ggml/src/libggml.a
    ${LLAMA_CPU_BUILD}/ggml/src/libggml-cpu.a
    ${LLAMA_CPU_BUILD}/ggml/src/libggml-base.a
    ${LLAMA_CPU_BUILD}/vendor/hash/libvendor-hash.a
    ${LLAMA_CPU_BUILD}/vendor/wuffs/libvendor-wuffs.a
)

foreach(_mtmd_lib IN LISTS MTMD_STATIC_LIBS)
    if(NOT EXISTS "${_mtmd_lib}")
        message(FATAL_ERROR
            "Missing CPU-only llama.cpp/mtmd archive: ${_mtmd_lib}\n"
            "Run ./scripts/build_vision_cpu.sh first.")
    endif()
endforeach()

add_library(mge_core STATIC
    ${EXL3_SOURCES}
    ${EXACT_CUDA_SOURCES}
    ${ATTN_CUDA_SOURCES}
    src/loader/safetensors_loader.cpp
    src/loader/solospec_loader.cpp
    src/engine/model.cpp
    src/engine/solospec.cpp
    src/server/atem_parser.cpp
    src/server/json_constraint.cpp
)
target_include_directories(mge_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${EXL3_DIR}
)
target_compile_options(mge_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver4 -mtune=znver4 -fno-plt -funroll-loops -Wall -Wextra>
)
target_link_libraries(mge_core PUBLIC CUDA::cudart ${CMAKE_DL_LIBS})

add_executable(muse_glimmer_server
    src/main.cpp
    src/engine/prefix_cache.cpp
    src/tokenizer/tokenizer.cpp
    src/server/chat_template.cpp
    src/server/http_server.cpp
    src/vision/vision_encoder.cpp
)
target_include_directories(muse_glimmer_server PRIVATE
    ${PCRE2_INCLUDE_DIR}
    ${LLAMA_CPP_DIR}/tools/mtmd
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include
    ${LLAMA_CPP_DIR}/ggml/src
)
target_compile_options(muse_glimmer_server PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver4 -mtune=znver4 -fno-plt -funroll-loops -Wall -Wextra>
)
target_link_libraries(muse_glimmer_server PRIVATE
    mge_core
    ${PCRE2_8_LIBRARY}
    Threads::Threads
    ${MTMD_STATIC_LIBS}
)
