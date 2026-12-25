#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_TAG="${LLAMA_TAG:-b13710}"
LLAMA_DIR="${REPO_ROOT}/third_party/llama.cpp"
BUILD_DIR="${LLAMA_DIR}/build-cpu"

if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    mkdir -p "${REPO_ROOT}/third_party"
    echo "[build_vision_cpu] Cloning ggml-org/llama.cpp (${LLAMA_TAG}) into ${LLAMA_DIR}..."
    git clone --depth 1 --branch "${LLAMA_TAG}" https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
    echo "[build_vision_cpu] Using existing checkout at ${LLAMA_DIR}"
fi

cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_OPENCL=OFF \
    -DGGML_HIP=OFF \
    -DGGML_SYCL=OFF \
    -DGGML_KOMPUTE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_RPC=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_NATIVE=ON \
    -DGGML_AVX512=ON \
    -DGGML_AVX512_VBMI=ON \
    -DGGML_AVX512_VNNI=ON \
    -DGGML_AVX512_BF16=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_CURL=OFF \
    -DMTMD_VIDEO=OFF \
    -DLLAMA_SUBPROCESS=OFF

cmake --build "${BUILD_DIR}" -j"$(nproc)" --target mtmd llama ggml ggml-cpu ggml-base vendor-hash vendor-wuffs

ARCHIVES=(
    "${BUILD_DIR}/tools/mtmd/libmtmd.a"
    "${BUILD_DIR}/src/libllama.a"
    "${BUILD_DIR}/ggml/src/libggml.a"
    "${BUILD_DIR}/ggml/src/libggml-cpu.a"
    "${BUILD_DIR}/ggml/src/libggml-base.a"
    "${BUILD_DIR}/vendor/hash/libvendor-hash.a"
    "${BUILD_DIR}/vendor/wuffs/libvendor-wuffs.a"
)

echo "[build_vision_cpu] Verifying zero CUDA backend symbols in static archives..."
for lib in "${ARCHIVES[@]}"; do
    if [[ ! -f "${lib}" ]]; then
        echo "ERROR: Missing expected archive: ${lib}" >&2
        exit 1
    fi
    if nm -u -g "${lib}" 2>/dev/null | grep -q "ggml_backend_cuda"; then
        echo "ERROR: Unexpected ggml_backend_cuda symbol found in ${lib}" >&2
        exit 1
    fi
done

echo "[build_vision_cpu] OK: CPU-only static mtmd/ggml archives ready at ${BUILD_DIR}"
