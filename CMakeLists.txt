cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES 120a-real CACHE STRING "CUDA architectures")
set(MGE_CPU_ARCH "znver4" CACHE STRING "Target CPU -march")
set(MGE_CPU_TUNE "" CACHE STRING "Target CPU -mtune")
option(MGE_STATIC_CUDART "Link CUDA runtime statically" OFF)

project(muse_glimmer_server VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(MGE_CPU_TUNE STREQUAL "")
    if(MGE_CPU_ARCH MATCHES "^x86-64")
        set(_MGE_TUNE "generic")
    else()
        set(_MGE_TUNE "${MGE_CPU_ARCH}")
    endif()
else()
    set(_MGE_TUNE "${MGE_CPU_TUNE}")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_path(PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
find_library(PCRE2_8_LIBRARY pcre2-8 REQUIRED)

if(MGE_STATIC_CUDART)
    set(MGE_CUDART_TARGET CUDA::cudart_static)
else()
    set(MGE_CUDART_TARGET CUDA::cudart)
endif()

set(STB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb)
if(NOT EXISTS "${STB_DIR}/stb_image.h")
    file(MAKE_DIRECTORY "${STB_DIR}")
    file(DOWNLOAD
        "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h"
        "${STB_DIR}/stb_image.h"
        STATUS STB_DL_STATUS
    )
    list(GET STB_DL_STATUS 0 STB_DL_CODE)
    if(NOT STB_DL_CODE EQUAL 0)
        message(FATAL_ERROR "Failed to download third_party/stb/stb_image.h: ${STB_DL_STATUS}")
    endif()
endif()

set(EXL3_FAST_CUDA_SOURCES
    src/kernels/exl3_gemm.cu
    src/kernels/draft_lmq.cu
)
set_source_files_properties(${EXL3_FAST_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;--use_fast_math;--extra-device-vectorization;-Xcompiler=-O3,-march=${MGE_CPU_ARCH},-mtune=${_MGE_TUNE},-fno-plt;-Xcudafe=--diag_suppress=177;-Xcudafe=--diag_suppress=20012"
)

set(EXACT_CUDA_SOURCES
    src/kernels/transformer_ops.cu
    src/kernels/kv_cache.cu
)
set_source_files_properties(${EXACT_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;--extra-device-vectorization;-Xcompiler=-O3,-march=${MGE_CPU_ARCH},-mtune=${_MGE_TUNE},-fno-plt"
)

set(FTZ_CUDA_SOURCES
    src/kernels/attention.cu
    src/kernels/dflash2_kernels.cu
    src/kernels/vision_kernels.cu
)
set_source_files_properties(${FTZ_CUDA_SOURCES} PROPERTIES
    COMPILE_OPTIONS "-O3;--ftz=true;--extra-device-vectorization;-Xcompiler=-O3,-march=${MGE_CPU_ARCH},-mtune=${_MGE_TUNE},-fno-plt;-Xcudafe=--diag_suppress=177;-Xcudafe=--diag_suppress=20012"
)

add_library(mge_core STATIC
    ${EXL3_FAST_CUDA_SOURCES}
    ${EXACT_CUDA_SOURCES}
    ${FTZ_CUDA_SOURCES}
    src/loader/safetensors_loader.cpp
    src/engine/dflash2.cpp
    src/engine/model.cpp
    src/engine/speculative.cpp
    src/server/atem_parser.cpp
    src/server/json_constraint.cpp
)
target_include_directories(mge_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(mge_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=${MGE_CPU_ARCH} -mtune=${_MGE_TUNE} -fno-plt -funroll-loops -Wall -Wextra>
)
target_link_libraries(mge_core PUBLIC ${MGE_CUDART_TARGET} ${CMAKE_DL_LIBS})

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
    ${STB_DIR}
)
target_compile_options(muse_glimmer_server PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=${MGE_CPU_ARCH} -mtune=${_MGE_TUNE} -fno-plt -funroll-loops -Wall -Wextra>
)
target_link_libraries(muse_glimmer_server PRIVATE
    mge_core
    ${PCRE2_8_LIBRARY}
    Threads::Threads
)
