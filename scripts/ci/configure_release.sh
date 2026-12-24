#!/usr/bin/env bash
# Configure a distributable build. Every job that takes part in one release build runs this same script, so the CUDA
# object shards and the final link get identical command lines and can share a ccache.
#
#   scripts/ci/configure_release.sh PLATFORM BUILD_DIR [extra cmake arguments]
#
# PLATFORM: ubuntu-cuda | arch-cuda | windows-cuda | linux-cpu | windows-cpu | macos
# Environment: CUDA_ROOT (CUDA platforms), ZEROMOE_RELEASE_VERSION (optional), CC/CXX (optional, Linux)
set -euo pipefail

platform="${1:?platform}"
build="${2:?build directory}"
shift 2

# One real code object per architecture. The last entry without a suffix also embeds PTX, which the driver compiles
# for GPUs newer than this list. CUDA 13 dropped Pascal and Volta (6x, 70). docs/binary-releases.md lists the cards.
archs_cuda13="75-real;80-real;86-real;89-real;90-real;100-real;120a-real;103"
archs_cuda12="60-real;61-real;70-real;${archs_cuda13}"

args=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF
      -DZEROMOE_BUNDLED_PCRE2=ON -DZEROMOE_RELEASE_VERSION="${ZEROMOE_RELEASE_VERSION:-}")

case "$platform" in
    macos)     args+=(-DGGML_CUDA=OFF -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0) ;;
    *-cpu)     args+=(-DGGML_CUDA=OFF -DGGML_AVX512_VNNI=ON) ;;
    *-cuda)
        : "${CUDA_ROOT:?CUDA_ROOT must point at the CUDA toolkit}"
        exe=""
        if [[ "$platform" == windows-* ]]; then exe=".exe"; fi
        archs="$archs_cuda12"
        if [[ "$platform" == arch-* ]]; then archs="$archs_cuda13"; fi
        args+=(-DGGML_CUDA=ON -DGGML_AVX512_VNNI=ON
               -DCMAKE_CUDA_COMPILER="${CUDA_ROOT}/bin/nvcc${exe}" -DCUDAToolkit_ROOT="${CUDA_ROOT}"
               -DCMAKE_CUDA_ARCHITECTURES="$archs")
        if command -v ccache >/dev/null; then args+=(-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache); fi
        ;;
    *) echo "unknown platform: $platform" >&2; exit 2 ;;
esac

case "$platform" in
    windows-*)
        # Name LLVM's OpenMP explicitly: without it the build silently falls back to single-threaded CPU kernels.
        llvm="$(cygpath -m "$(dirname "$(dirname "$(command -v clang-cl)")")")"
        args+=(-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl
               "-DOpenMP_C_FLAGS=-Xclang -fopenmp" "-DOpenMP_CXX_FLAGS=-Xclang -fopenmp"
               -DOpenMP_C_LIB_NAMES=libomp -DOpenMP_CXX_LIB_NAMES=libomp
               "-DOpenMP_libomp_LIBRARY=${llvm}/lib/libomp.lib")
        ;;
    # Libraries are looked up next to the binary first, then where the distribution's CUDA package puts them.
    ubuntu-cuda) args+=(-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN/lib"
                        -DCMAKE_CUDA_HOST_COMPILER="${CXX:-g++}") ;;
    arch-cuda) args+=(-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN/lib:/opt/cuda/lib"
                      -DCMAKE_CUDA_HOST_COMPILER="${CXX:-g++}") ;;
esac

cmake -S . -B "$build" "${args[@]}" "$@"

if [[ "$platform" != macos ]] && ! grep -q '^OpenMP_CXX_SPEC_DATE:' "$build/CMakeCache.txt"; then
    echo "OpenMP was not found; the CPU kernels would run on one thread" >&2
    exit 1
fi
