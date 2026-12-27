cmake_minimum_required(VERSION 3.25)
project(ZeroMoE VERSION 0.1.0 LANGUAGES CXX)

# Windows: clang-cl compiles the C++ sources (GNU builtins, C++23), nvcc + cl.exe only the .cu files. ggml is linked
# statically because the patched scheduler calls back into the engine, which a DLL cannot resolve.
if(WIN32)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "ZeroMoE: the Windows build needs clang-cl (-DCMAKE_C_COMPILER=clang-cl "
                            "-DCMAKE_CXX_COMPILER=clang-cl); see docs/binary-releases.md")
    endif()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Windows links ggml statically" FORCE)
endif()

# Version/provenance reported by `zeromoe --version`. Captured at configure
# time so a rebuild in the same tree reports the source it was compiled from.
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE ZEROMOE_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT ZEROMOE_GIT_COMMIT)
    set(ZEROMOE_GIT_COMMIT "unknown")
endif()
execute_process(
    COMMAND git status --porcelain
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE ZEROMOE_GIT_DIRTY
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(ZEROMOE_GIT_DIRTY AND NOT ZEROMOE_GIT_COMMIT STREQUAL "unknown")
    string(APPEND ZEROMOE_GIT_COMMIT "-dirty")
endif()
set(ZEROMOE_RELEASE_VERSION "" CACHE STRING "Version reported by --version (default: the project version)")
if(NOT ZEROMOE_RELEASE_VERSION)
    set(ZEROMOE_RELEASE_VERSION "${PROJECT_VERSION}")
endif()
set(ZEROMOE_VERSION_DEFINITIONS
    ZEROMOE_VERSION="${ZEROMOE_RELEASE_VERSION}"
    ZEROMOE_GIT_COMMIT="${ZEROMOE_GIT_COMMIT}")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolver/default/binding tests need neither CUDA nor model weights.
enable_testing()
add_executable(graph_settings_test tests/test_graph_settings.cpp)
target_include_directories(graph_settings_test PRIVATE core models/graph backends/cpu)
add_test(NAME graph_settings COMMAND graph_settings_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_settings_defaults.snapshot")
add_executable(graph_settings_binding_test tests/test_graph_settings_binding.cpp)
target_include_directories(graph_settings_binding_test PRIVATE core models/graph)
find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)
option(ZEROMOE_BUNDLED_PCRE2 "Download PCRE2 and link it statically (used by the binary releases)" OFF)
if(ZEROMOE_BUNDLED_PCRE2)
    include(FetchContent)
    block()
        set(BUILD_SHARED_LIBS OFF)
        set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
        set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
        FetchContent_Declare(pcre2
            URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.50/pcre2-10.50.tar.gz
            URL_HASH SHA256=6b82c13aec938cc8187e31d067277160ebd2262524c3ecd2dbf392511d623e4d)
        FetchContent_MakeAvailable(pcre2)
    endblock()
    add_library(zeromoe_pcre2 INTERFACE)
    target_link_libraries(zeromoe_pcre2 INTERFACE pcre2-8-static)
    target_compile_definitions(zeromoe_pcre2 INTERFACE PCRE2_STATIC)
    add_library(PkgConfig::PCRE2 ALIAS zeromoe_pcre2)
elseif(PkgConfig_FOUND)
    pkg_check_modules(PCRE2 QUIET IMPORTED_TARGET libpcre2-8)
endif()
function(zeromoe_enable_inkling_tokenizer target visibility)
    if(TARGET PkgConfig::PCRE2)
        target_compile_definitions(${target} ${visibility} ZEROMOE_USE_PCRE2=1)
        target_link_libraries(${target} ${visibility} PkgConfig::PCRE2)
    endif()
endfunction()
target_link_libraries(graph_settings_binding_test PRIVATE Threads::Threads)
add_test(NAME graph_settings_binding COMMAND graph_settings_binding_test)
set_tests_properties(graph_settings_binding PROPERTIES LABELS
    "Qwen graph placement resolved typed graph settings")

add_executable(memory_reserve_test tests/test_memory_reserve.cpp)
target_include_directories(memory_reserve_test PRIVATE core)
add_test(NAME memory_reserve COMMAND memory_reserve_test)

add_executable(link_balance_test tests/test_link_balance.cpp)
target_include_directories(link_balance_test PRIVATE models/graph)
add_test(NAME link_balance COMMAND link_balance_test)
add_executable(miss_balance_test tests/test_miss_balance.cpp)
target_include_directories(miss_balance_test PRIVATE models/graph)
add_test(NAME miss_balance COMMAND miss_balance_test)
add_executable(copy_pool_test tests/test_copy_pool.cpp)
target_include_directories(copy_pool_test PRIVATE models/graph)
target_link_libraries(copy_pool_test PRIVATE Threads::Threads)
add_test(NAME copy_pool COMMAND copy_pool_test)

add_executable(dsv41_layer_range_test tests/test_dsv41_layer_range.cpp)
target_include_directories(dsv41_layer_range_test PRIVATE models/deepseek)
add_test(NAME dsv41_layer_range COMMAND dsv41_layer_range_test)
add_executable(dsv41_kv_codec_test tests/dsv41_kv_codec_test.cpp)
target_include_directories(dsv41_kv_codec_test PRIVATE models/deepseek)
add_test(NAME dsv41_kv_codec COMMAND dsv41_kv_codec_test)

add_executable(inkling2_spec_test tests/test_inkling2_spec.cpp)
target_include_directories(inkling2_spec_test PRIVATE models/base memory core models/graph backends/cpu)
add_test(NAME inkling2_spec COMMAND inkling2_spec_test)
add_executable(minicpm5_spec_test tests/test_minicpm5_spec.cpp)
target_include_directories(minicpm5_spec_test PRIVATE models/base memory core models/graph backends/cpu)
add_test(NAME minicpm5_spec COMMAND minicpm5_spec_test)
add_executable(nemochonk_spec_test tests/test_nemochonk_spec.cpp)
target_include_directories(nemochonk_spec_test PRIVATE models/base memory core models/graph backends/cpu)
add_test(NAME nemochonk_spec COMMAND nemochonk_spec_test)
if(TARGET PkgConfig::PCRE2)
    add_executable(inkling2_tokenizer_test tests/test_inkling2_tokenizer.cpp)
    target_include_directories(inkling2_tokenizer_test PRIVATE models/base memory core models/graph backends/cpu)
    zeromoe_enable_inkling_tokenizer(inkling2_tokenizer_test PRIVATE)
    add_test(NAME inkling2_tokenizer COMMAND inkling2_tokenizer_test)
    add_executable(minicpm5_tokenizer_test tests/test_minicpm5_tokenizer.cpp)
    target_include_directories(minicpm5_tokenizer_test PRIVATE models/base memory core models/graph backends/cpu)
    zeromoe_enable_inkling_tokenizer(minicpm5_tokenizer_test PRIVATE)
    add_test(NAME minicpm5_tokenizer COMMAND minicpm5_tokenizer_test)
    add_executable(deepseek_tokenizer_test tests/test_deepseek_tokenizer.cpp)
    target_include_directories(deepseek_tokenizer_test PRIVATE models/base memory core models/graph backends/cpu)
    zeromoe_enable_inkling_tokenizer(deepseek_tokenizer_test PRIVATE)
    add_test(NAME deepseek_tokenizer COMMAND deepseek_tokenizer_test)
    add_executable(nemochonk_tokenizer_test tests/test_nemochonk_tokenizer.cpp)
    target_include_directories(nemochonk_tokenizer_test PRIVATE models/base memory core models/graph backends/cpu)
    zeromoe_enable_inkling_tokenizer(nemochonk_tokenizer_test PRIVATE)
    add_test(NAME nemochonk_tokenizer COMMAND nemochonk_tokenizer_test)
    add_executable(qwen2_tokenizer_test tests/test_qwen2_tokenizer.cpp)
    target_include_directories(qwen2_tokenizer_test PRIVATE models/base memory core models/graph backends/cpu)
    zeromoe_enable_inkling_tokenizer(qwen2_tokenizer_test PRIVATE)
    add_test(NAME qwen2_tokenizer COMMAND qwen2_tokenizer_test)
else()
    message(STATUS "ZeroMoE: PCRE2 not found; the Inkling, MiniCPM5 and NemoChonk tokenizers will reject models until rebuilt with libpcre2-8")
endif()

add_executable(mtp_graph_contract_test EXCLUDE_FROM_ALL
    tests/test_mtp_graph_contract.cpp)
target_include_directories(mtp_graph_contract_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph)

add_executable(expert_promotion_test EXCLUDE_FROM_ALL
    tests/test_expert_promotion.cpp)
target_include_directories(expert_promotion_test PRIVATE models/graph)
add_test(NAME expert_promotion COMMAND expert_promotion_test)

add_executable(expert_promotion_mode_test EXCLUDE_FROM_ALL
    tests/test_expert_promotion_mode.cpp)
target_include_directories(expert_promotion_mode_test PRIVATE core)
add_test(NAME expert_promotion_mode COMMAND expert_promotion_mode_test)

add_executable(mtp_speculation_test EXCLUDE_FROM_ALL
    tests/test_mtp_speculation.cpp)
target_include_directories(mtp_speculation_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph ${CMAKE_CURRENT_SOURCE_DIR}/models/spec)

add_executable(top_p_test EXCLUDE_FROM_ALL tests/test_top_p.cpp)
target_include_directories(top_p_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core)
if(NOT MSVC)
    target_compile_options(top_p_test PRIVATE -fopenmp-simd)
endif()
add_test(NAME top_p COMMAND top_p_test)

find_package(Threads REQUIRED)
add_executable(graph_launcher_test EXCLUDE_FROM_ALL tests/test_graph_launcher.cpp)
target_include_directories(graph_launcher_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/models/graph)
target_link_libraries(graph_launcher_test PRIVATE Threads::Threads)
add_test(NAME graph_launcher COMMAND graph_launcher_test)

add_executable(block_speculation_test EXCLUDE_FROM_ALL
    tests/test_block_speculation.cpp)
target_include_directories(block_speculation_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph ${CMAKE_CURRENT_SOURCE_DIR}/models/spec)
add_test(NAME block_speculation COMMAND block_speculation_test)

if(NOT WIN32)
    add_executable(direct_read_test EXCLUDE_FROM_ALL tests/test_direct_read.cpp)
    target_include_directories(direct_read_test PRIVATE core memory models/base models/graph backends/cpu backends/ggml)
    target_link_libraries(direct_read_test PRIVATE Threads::Threads)
    add_test(NAME direct_read COMMAND direct_read_test)
endif()

add_executable(window_policy_test EXCLUDE_FROM_ALL
    tests/test_window_policy.cpp)
target_include_directories(window_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/models/spec)
add_test(NAME window_policy COMMAND window_policy_test)

add_executable(promotion_policy_test EXCLUDE_FROM_ALL
    tests/test_promotion_policy.cpp)
target_include_directories(promotion_policy_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph)
add_test(NAME promotion_policy COMMAND promotion_policy_test)

add_executable(live_telemetry_test EXCLUDE_FROM_ALL
    tests/test_live_telemetry.cpp)
target_include_directories(live_telemetry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/core)
add_test(NAME live_telemetry COMMAND live_telemetry_test)

# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------
if(NOT DEFINED GGML_CUDA)
    if(APPLE)
        set(_ZEROMOE_GGML_CUDA_DEFAULT OFF)
    else()
        set(_ZEROMOE_GGML_CUDA_DEFAULT ON)
    endif()
    set(GGML_CUDA ${_ZEROMOE_GGML_CUDA_DEFAULT} CACHE BOOL "ggml: use CUDA")
endif()
if(APPLE AND GGML_CUDA)
    set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
    message(STATUS "ZeroMoE: Apple platform uses the CPU/Metal engine; forcing GGML_CUDA=OFF")
endif()
# ZEROMOE_USE_GGML_CUDA is internal. CUDA builds link ggml-cuda and define
# this capability macro to guard CUDA-only translation units.
#
# Metal/MPS is the only GPU path on macOS, so default it on for Apple Silicon.
# Everywhere else the option is inert (and warns if forced ON below).
set(_ZEROMOE_METAL_DEFAULT OFF)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    set(_ZEROMOE_METAL_DEFAULT ON)
endif()
option(ZEROMOE_METAL
       "Enable Apple Metal/MPS dispatch for prefill-sized F32 matmul (Apple Silicon)"
       ${_ZEROMOE_METAL_DEFAULT})

# MLX is the native Apple-silicon tensor runtime (Metal GPU + unified memory).
# It is an optional backend: the GGUF CPU engine remains the macOS default.
set(_ZEROMOE_MLX_DEFAULT OFF)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    set(_ZEROMOE_MLX_DEFAULT ON)
endif()
option(ZEROMOE_MLX
       "Enable the native MLX backend for macOS safetensors models"
       ${_ZEROMOE_MLX_DEFAULT})

if(ZEROMOE_MLX AND NOT (APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64"))
    message(STATUS "ZeroMoE: MLX backend is Apple-silicon only; disabling ZEROMOE_MLX")
    set(ZEROMOE_MLX OFF CACHE BOOL "Enable the native MLX backend for macOS safetensors models" FORCE)
endif()

set(ZEROMOE_MLX_INCLUDE_DIR "" CACHE PATH "MLX include directory")
set(ZEROMOE_MLX_LIBRARY "" CACHE FILEPATH "libmlx shared library")
if(ZEROMOE_MLX)
    find_path(_ZEROMOE_MLX_INCLUDE mlx/mlx.h
        HINTS ${ZEROMOE_MLX_INCLUDE_DIR} ${MLX_ROOT}/include
        PATHS /opt/homebrew/include /usr/local/include)
    find_library(_ZEROMOE_MLX_LIBRARY mlx
        HINTS ${ZEROMOE_MLX_LIBRARY} ${MLX_ROOT}/lib
        PATHS /opt/homebrew/lib /usr/local/lib)
    if(NOT _ZEROMOE_MLX_INCLUDE OR NOT _ZEROMOE_MLX_LIBRARY)
        # Fall back to the Python wheel, which ships headers and libmlx.dylib.
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                    "import mlx.core,os;p=os.path.dirname(mlx.core.__file__);print(os.path.join(p,'include'));print(os.path.join(p,'lib'))"
                OUTPUT_VARIABLE _ZEROMOE_MLX_PY_PATHS
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(_ZEROMOE_MLX_PY_PATHS)
                string(REPLACE "\n" ";" _ZEROMOE_MLX_PY_PATHS "${_ZEROMOE_MLX_PY_PATHS}")
                list(GET _ZEROMOE_MLX_PY_PATHS 0 _ZEROMOE_MLX_PY_INCLUDE)
                list(GET _ZEROMOE_MLX_PY_PATHS 1 _ZEROMOE_MLX_PY_LIB)
                find_path(_ZEROMOE_MLX_INCLUDE mlx/mlx.h HINTS ${_ZEROMOE_MLX_PY_INCLUDE} NO_DEFAULT_PATH)
                find_library(_ZEROMOE_MLX_LIBRARY mlx HINTS ${_ZEROMOE_MLX_PY_LIB} NO_DEFAULT_PATH)
                if(_ZEROMOE_MLX_LIBRARY)
                    get_filename_component(_ZEROMOE_MLX_RUNTIME_DIR "${_ZEROMOE_MLX_LIBRARY}" DIRECTORY)
                endif()
            endif()
        endif()
    endif()
    if(_ZEROMOE_MLX_INCLUDE AND _ZEROMOE_MLX_LIBRARY)
        set(ZEROMOE_MLX_INCLUDE_DIR "${_ZEROMOE_MLX_INCLUDE}" CACHE PATH "" FORCE)
        set(ZEROMOE_MLX_LIBRARY "${_ZEROMOE_MLX_LIBRARY}" CACHE FILEPATH "" FORCE)
        if(NOT _ZEROMOE_MLX_RUNTIME_DIR)
            get_filename_component(_ZEROMOE_MLX_RUNTIME_DIR "${_ZEROMOE_MLX_LIBRARY}" DIRECTORY)
        endif()
        message(STATUS "ZeroMoE: MLX backend enabled (${ZEROMOE_MLX_LIBRARY})")
    else()
        message(STATUS "ZeroMoE: MLX not found; install mlx or set ZEROMOE_MLX_LIBRARY/INCLUDE_DIR")
        set(ZEROMOE_MLX OFF)
    endif()
endif()

option(ZEROMOE_MLX_ONLY
       "Configure only the MLX backend (skip the GGML/CPU engine)"
       OFF)
if(ZEROMOE_MLX_ONLY AND ZEROMOE_MLX)
    message(STATUS "ZeroMoE: MLX-only configure")
    enable_testing()
    add_library(zeromoe_mlx_runtime STATIC
        backends/mlx/mlx_tokenizer.cpp
        backends/mlx/mlx_config.cpp
        backends/mlx/mlx_weights.cpp
        backends/mlx/mlx_inkling2.cpp
        backends/mlx/mlx_gguf.cpp
        backends/mlx/mlx_iq.cpp
        backends/mlx/mlx_delta_net.cpp
        backends/mlx/mlx_qwen4.cpp
        backends/mlx/mlx_qwen4_ops.cpp
        backends/mlx/mlx_dspark.cpp
        backends/mlx/mlx_minicpm5.cpp
        backends/mlx/mlx_model.cpp
        backends/mlx/ane_bridge.mm
        models/base/safetensors_adapter.cpp)
    target_include_directories(zeromoe_mlx_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/models
        ${CMAKE_CURRENT_SOURCE_DIR}/models/base
        ${CMAKE_CURRENT_SOURCE_DIR}/core
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx
        ${ZEROMOE_MLX_INCLUDE_DIR})
    target_link_libraries(zeromoe_mlx_runtime PUBLIC ${ZEROMOE_MLX_LIBRARY})
    if(TARGET PkgConfig::PCRE2)
        target_link_libraries(zeromoe_mlx_runtime PUBLIC PkgConfig::PCRE2)
        target_compile_definitions(zeromoe_mlx_runtime PUBLIC ZEROMOE_USE_PCRE2=1)
    endif()
    find_library(COREML_FRAMEWORK CoreML REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_link_libraries(zeromoe_mlx_runtime PUBLIC
        ${COREML_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    set_source_files_properties(backends/mlx/ane_bridge.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc")

    add_executable(zeromoe_mlx backends/mlx/mlx_main.cpp)
    target_link_libraries(zeromoe_mlx PRIVATE zeromoe_mlx_runtime)
    set_target_properties(zeromoe_mlx PROPERTIES
        BUILD_RPATH "${_ZEROMOE_MLX_RUNTIME_DIR}")
    if(TARGET PkgConfig::PCRE2)
        add_executable(mlx_tokenizer_test tests/test_mlx_tokenizer.cpp)
        target_link_libraries(mlx_tokenizer_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_tokenizer COMMAND mlx_tokenizer_test)
        add_executable(mlx_gguf_test tests/test_mlx_gguf.cpp)
        target_link_libraries(mlx_gguf_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_gguf COMMAND mlx_gguf_test)
        add_executable(mlx_sampler_test tests/test_mlx_sampler.cpp)
        target_link_libraries(mlx_sampler_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_sampler COMMAND mlx_sampler_test)
        add_executable(mlx_minicpm5_tokenizer_test tests/test_mlx_minicpm5_tokenizer.cpp)
        target_link_libraries(mlx_minicpm5_tokenizer_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_minicpm5_tokenizer COMMAND mlx_minicpm5_tokenizer_test)
    endif()
    add_executable(mlx_delta_net_test tests/test_mlx_delta_net.cpp)
    target_link_libraries(mlx_delta_net_test PRIVATE zeromoe_mlx_runtime)
    add_test(NAME mlx_delta_net COMMAND mlx_delta_net_test)
    add_executable(mlx_qwen4_ops_test tests/test_mlx_qwen4_ops.cpp)
    target_link_libraries(mlx_qwen4_ops_test PRIVATE zeromoe_mlx_runtime)
    add_test(NAME mlx_qwen4_ops COMMAND mlx_qwen4_ops_test)
    add_executable(mlx_iq_test tests/test_mlx_iq.cpp)
    target_link_libraries(mlx_iq_test PRIVATE zeromoe_mlx_runtime)
    add_test(NAME mlx_iq COMMAND mlx_iq_test)
    add_executable(mlx_slot_cache_test tests/test_mlx_slot_cache.cpp)
    target_include_directories(mlx_slot_cache_test PRIVATE backends/mlx)
    add_test(NAME mlx_slot_cache COMMAND mlx_slot_cache_test)
    add_executable(mlx_safetensors_test tests/test_mlx_safetensors.cpp)
    target_link_libraries(mlx_safetensors_test PRIVATE zeromoe_mlx_runtime)
    add_test(NAME mlx_safetensors COMMAND mlx_safetensors_test)
    message(STATUS "ZeroMoE: MLX-only configure done")
    return()
endif()

# Resolve the architecture list before add_subdirectory(ggml): ggml-cuda
# creates its CUDA targets during that call, so detecting architectures later
# would affect ZeroMoE's kernels but leave ggml-cuda with a different target.
if(GGML_CUDA AND
   (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
    CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
    CMAKE_CUDA_ARCHITECTURES STREQUAL "native"))
    execute_process(
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/detect_cuda_arch.sh"
        RESULT_VARIABLE _zeromoe_detect_arch_result
        OUTPUT_VARIABLE _zeromoe_detected_archs
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_VARIABLE _zeromoe_detect_arch_error)
    if(_zeromoe_detect_arch_result EQUAL 0 AND _zeromoe_detected_archs)
        set(CMAKE_CUDA_ARCHITECTURES "${_zeromoe_detected_archs}")
        message(STATUS "ZeroMoE auto-detected CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES native)
        message(STATUS "ZeroMoE CUDA architecture detection unavailable; using CMake native")
        if(_zeromoe_detect_arch_error)
            string(STRIP "${_zeromoe_detect_arch_error}" _zeromoe_detect_arch_error)
            message(STATUS "ZeroMoE CUDA architecture detection detail: ${_zeromoe_detect_arch_error}")
        endif()
    endif()
endif()

# CUDA builds require ggml-cuda because the full-graph entry point is compiled
# in its CUDA-only translation unit; CPU-only builds leave the capability macro
# undefined and use the CPU/NEON path instead.
set(ZEROMOE_USE_GGML_CUDA ${GGML_CUDA})

# ZeroMoE always links ggml for reference dequantizers. The default fetches a
# stable llama.cpp release and builds it in-tree; point ZEROMOE_GGML_ROOT or
# ZEROMOE_GGML_PREBUILT_DIR at an existing tree to reuse it instead.

# Detect Apple Silicon (M1/M2/M3/M4/M5 all share arm64; M3+ specific flags are
# applied below when the compiler supports them).
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    set(ZEROMOE_APPLE_SILICON ON)
    message(STATUS "ZeroMoE: Apple Silicon (arm64) detected")
else()
    set(ZEROMOE_APPLE_SILICON OFF)
endif()

if(ZEROMOE_METAL AND NOT ZEROMOE_APPLE_SILICON)
    message(WARNING
        "ZEROMOE_METAL=ON is only supported on Apple Silicon (arm64); "
        "the option is ignored on this platform")
endif()

# ---------------------------------------------------------------------------
# AVX-512/F16C compile flags (x86 only). kernels_cpu.cpp, attention_layer.cpp,
# and execution_layer.cpp use these intrinsics unconditionally with no
# __attribute__((target(...))) of their own, so the compiling TARGET must
# supply matching flags or GCC either silently changes the calling
# convention for __m512 params/returns (-Wpsabi) or, on stricter versions,
# hard-errors on always_inline intrinsics (_cvtsh_ss, _mm512_storeu_ps,
# _mm512_xor_ps, ...) refusing to inline into a function that isn't itself
# compiled with a matching target -- exactly the "target specific option
# mismatch" build failure this was added to fix. F/BW/VL alone turned out
# insufficient: _mm512_xor_ps and _mm512_insertf32x8/_mm512_inserti32x8
# (kernels_cpu.cpp's IQ2/IQ3 sign-unpacking) are AVX512DQ, not F/BW/VL, and
# only surfaced as a SEPARATE build failure one intrinsic at a time. Rather
# than continue that one-header-at-a-time discovery, this uses the
# standard "Skylake-X baseline" bundle (F+CD+BW+DQ+VL) -- the full set
# every mainstream AVX-512 CPU since Skylake-X ships together as one unit,
# unlike the genuinely-later, genuinely-optional extensions (VNNI, VBMI,
# ...) that arrived piecemeal in Cascade Lake/Ice Lake+ and aren't safe to
# assume. Checked as one combined flag string (not assumed) so a compiler
# without AVX-512 support reports it here. CLAUDE.md documents AVX-512 as a
# hard requirement for these files, so a compiler that rejects the flags is
# a build failure at these exact sources. Deliberately NOT -mavx512vnni: the source
# already compile-time-gates its VNNI fast path (#if
# defined(__AVX512VNNI__)). Keep this separate from the base AVX-512 target:
# an AVX-512 CPU without VNNI can disable the upstream GGML_AVX512_VNNI option
# to avoid a SIGILL while retaining the required AVX-512 baseline.
# ---------------------------------------------------------------------------
# Host CPU capability detection (x86-64).
#
# The compiler accepting -mavx512* says nothing about the machine that will run
# the binary, and the gap is not a build error: the first kernel call executes
# an AVX-512 instruction and the process dies with SIGILL. Read the real host
# feature set here, where the message can name the CPU and the missing flags.
#
# Each result is tri-state: ON, OFF, or UNKNOWN when the platform was not
# inspected (Windows, a cross-compile, an unreadable /proc). UNKNOWN keeps the
# historical behaviour of trusting the requested flags.
# ---------------------------------------------------------------------------
set(ZEROMOE_HOST_X86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    set(ZEROMOE_HOST_X86 ON)
endif()

# Match whole feature tokens only, so "avx512f" does not match "avx512fp16".
function(_zeromoe_cpu_has_token haystack token out_var)
    if(" ${haystack} " MATCHES "[^A-Za-z0-9_]${token}[^A-Za-z0-9_]")
        set(${out_var} ON PARENT_SCOPE)
    else()
        set(${out_var} OFF PARENT_SCOPE)
    endif()
endfunction()

set(ZEROMOE_HOST_AVX512 "UNKNOWN")
set(ZEROMOE_HOST_AVX512_VNNI "UNKNOWN")
set(_zeromoe_missing_cpu_features "")
if(ZEROMOE_HOST_X86 AND NOT ZEROMOE_APPLE_SILICON AND NOT CMAKE_CROSSCOMPILING)
    set(_zeromoe_cpu_features "")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/proc/cpuinfo")
        file(READ /proc/cpuinfo _zeromoe_cpuinfo)
        string(REGEX MATCHALL "flags[ \t]*:[^\n]*" _zeromoe_flag_lines "${_zeromoe_cpuinfo}")
        string(REPLACE ";" " " _zeromoe_cpu_features "${_zeromoe_flag_lines}")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        # Intel Macs keep the classic CPUID leaves in machdep.cpu.features and
        # AVX-512 (leaf 7) in machdep.cpu.leaf7_features; read both.
        execute_process(
            COMMAND sysctl -n machdep.cpu.features machdep.cpu.leaf7_features
            OUTPUT_VARIABLE _zeromoe_cpu_features
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        string(REPLACE "\n" " " _zeromoe_cpu_features "${_zeromoe_cpu_features}")
    endif()
    # Linux reports lowercase flag names, macOS uppercase ones.
    string(TOLOWER "${_zeromoe_cpu_features}" _zeromoe_cpu_features)

    if(NOT _zeromoe_cpu_features STREQUAL "")
        foreach(_feature avx512f avx512cd avx512bw avx512dq avx512vl)
            _zeromoe_cpu_has_token("${_zeromoe_cpu_features}" "${_feature}" _have)
            if(NOT _have)
                string(APPEND _zeromoe_missing_cpu_features " -m${_feature}")
            endif()
        endforeach()
        string(STRIP "${_zeromoe_missing_cpu_features}" _zeromoe_missing_cpu_features)
        if(_zeromoe_missing_cpu_features)
            set(ZEROMOE_HOST_AVX512 OFF)
        else()
            set(ZEROMOE_HOST_AVX512 ON)
        endif()

        _zeromoe_cpu_has_token("${_zeromoe_cpu_features}" "avx512_vnni" _have_vnni)
        if(_have_vnni)
            set(ZEROMOE_HOST_AVX512_VNNI ON)
        else()
            set(ZEROMOE_HOST_AVX512_VNNI OFF)
        endif()

        if(ZEROMOE_HOST_AVX512)
            message(STATUS "ZeroMoE: host CPU AVX-512 baseline (F/CD/BW/DQ/VL): yes")
        else()
            message(STATUS "ZeroMoE: host CPU AVX-512 baseline (F/CD/BW/DQ/VL): NO "
                           "(missing ${_zeromoe_missing_cpu_features})")
        endif()
        message(STATUS "ZeroMoE: host CPU AVX-512 VNNI: ${ZEROMOE_HOST_AVX512_VNNI}")
    endif()
endif()

# A non-native AVX-512 VNNI build explicitly targets a deployment CPU,
# as used by setup.sh --release-binary. Derive this from upstream GGML settings
# instead of exposing a ZeroMoE-only safety bypass.
set(_ZEROMOE_AVX512_DEPLOYMENT_TARGET OFF)
if(DEFINED GGML_NATIVE AND NOT GGML_NATIVE AND
   DEFINED GGML_AVX512_VNNI AND GGML_AVX512_VNNI)
    set(_ZEROMOE_AVX512_DEPLOYMENT_TARGET ON)
endif()
if(ZEROMOE_HOST_AVX512 STREQUAL "OFF")
    if(_ZEROMOE_AVX512_DEPLOYMENT_TARGET)
        message(STATUS "ZeroMoE: build host lacks ${_zeromoe_missing_cpu_features}; "
                       "non-native GGML_AVX512_VNNI=ON build targets a deployment CPU")
    else()
        message(FATAL_ERROR "ZeroMoE: host CPU lacks ${_zeromoe_missing_cpu_features}. "
            "The engine requires AVX-512 F/CD/BW/DQ/VL. Build on a compatible host "
            "or use GGML_NATIVE=OFF and GGML_AVX512_VNNI=ON for a deployment target.")
    endif()
endif()

if(NOT DEFINED GGML_AVX512_VNNI)
    # Match llama.cpp's option name while keeping ZeroMoE's validated x86
    # default. Apple Silicon uses NEON and must not inherit the x86 setting.
    # A host without VNNI must not inherit "on": ggml's -mavx512vnni code path
    # would fault at the first quantized dot product.
    if(ZEROMOE_APPLE_SILICON)
        set(_zeromoe_vnni_default OFF)
    elseif(ZEROMOE_HOST_AVX512_VNNI STREQUAL "OFF")
        set(_zeromoe_vnni_default OFF)
    else()
        set(_zeromoe_vnni_default ON)
    endif()
    set(GGML_AVX512_VNNI ${_zeromoe_vnni_default} CACHE BOOL "ggml: enable AVX512-VNNI")
    if(ZEROMOE_HOST_AVX512_VNNI STREQUAL "OFF")
        message(STATUS "ZeroMoE: host CPU has no AVX-512 VNNI; defaulting GGML_AVX512_VNNI=OFF")
    endif()
elseif(GGML_AVX512_VNNI AND ZEROMOE_HOST_AVX512_VNNI STREQUAL "OFF")
    if(_ZEROMOE_AVX512_DEPLOYMENT_TARGET)
        message(STATUS "ZeroMoE: GGML_AVX512_VNNI=ON for a non-VNNI build host; "
                       "deployment target must support VNNI")
    else()
        message(WARNING "ZeroMoE: GGML_AVX512_VNNI=ON but this host CPU has no AVX-512 "
                        "VNNI; ggml will emit VNNI instructions that fault here")
    endif()
endif()
if(ZEROMOE_APPLE_SILICON AND GGML_AVX512_VNNI)
    message(FATAL_ERROR "GGML_AVX512_VNNI is x86-only; set it OFF on Apple Silicon")
endif()
set(ZEROMOE_AVX512_FLAGS "")
if(NOT ZEROMOE_APPLE_SILICON)
    # ZeroMoE's x86 CPU kernels require the AVX-512 baseline. VNNI remains a
    # separate upstream option because some AVX-512 CPUs do not implement it.
    set(GGML_AVX512 ON CACHE BOOL "" FORCE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mf16c" ZEROMOE_HAS_AVX512_FLAGS)
    if(ZEROMOE_HAS_AVX512_FLAGS)
        set(ZEROMOE_AVX512_FLAGS -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mf16c)
    else()
        message(WARNING "ZeroMoE: compiler does not accept AVX-512/F16C flags -- "
                         "kernels_cpu.cpp/attention_layer.cpp/execution_layer.cpp require "
                         "AVX-512 (see CLAUDE.md) and may fail to build without them")
    endif()
    if(GGML_AVX512_VNNI)
        check_cxx_compiler_flag("-mavx512vnni" ZEROMOE_HAS_AVX512_VNNI_FLAG)
        if(NOT ZEROMOE_HAS_AVX512_VNNI_FLAG)
            message(FATAL_ERROR
                    "ZeroMoE: GGML_AVX512_VNNI=ON, but the compiler "
                    "does not accept -mavx512vnni")
        endif()
        list(APPEND ZEROMOE_AVX512_FLAGS -mavx512vnni)
    endif()
    if(WIN32)
        # cl.exe, nvcc's host compiler there, does not know these flags.
        list(TRANSFORM ZEROMOE_AVX512_FLAGS REPLACE "(.+)" "$<$<COMPILE_LANGUAGE:CXX>:\\1>")
    endif()
endif()

# ---------------------------------------------------------------------------
# OpenMP (used by CPU kernels and some reference loops)
# ---------------------------------------------------------------------------
if(NOT DEFINED GGML_OPENMP)
    # Keep llama.cpp's GGML_OPENMP name and default it on for ZeroMoE builds.
    set(GGML_OPENMP ON CACHE BOOL "ggml: use OpenMP")
endif()
find_package(OpenMP)

# ---------------------------------------------------------------------------
# ggml integration
# ---------------------------------------------------------------------------
# Default to a stable, verified ggml tag in the ggerganov/ggml repo.
# (The old "b3923" string was not a valid tag in either ggml or llama.cpp.)
set(ZEROMOE_GGML_COMMIT "a48159cd9903ccaaa585f393ec086a0a921d89b5" CACHE STRING "llama.cpp commit whose ggml/ directory is built (used when the third_party/llama.cpp submodule is absent)")
set(ZEROMOE_GGML_ROOT "" CACHE PATH "Path to a local ggml checkout (fetched automatically if empty)")

# Disable ggml backends not used by this engine. GGML_CUDA is initialized
# before the ggml subproject is configured and remains the user's build switch.
set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
message(STATUS "ZeroMoE: GGML_CUDA_GRAPHS=ON (required for CUDA full-graph runtime)")
set(GGML_HIPBLAS     OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN      OFF CACHE BOOL "" FORCE)
set(GGML_SYCL        OFF CACHE BOOL "" FORCE)
if(GGML_OPENMP AND NOT OpenMP_CXX_FOUND)
    message(WARNING "GGML_OPENMP=ON requested, but OpenMP was not found; ggml CPU backend will use its native threadpool")
endif()
message(STATUS "ZeroMoE: GGML_OPENMP=${GGML_OPENMP}")
# Keep ggml and ZeroMoE CPU kernels on the same VNNI ISA choice. The upstream
# GGML_AVX512_VNNI cache variable is the single setting for both.
message(STATUS
    "ZeroMoE: GGML_AVX512_VNNI=${GGML_AVX512_VNNI} (ZeroMoE and ggml CPU kernels)")

# ZeroMoE's macOS engine never creates a ggml backend or scheduler; it uses
# ggml only for reference dequantization, so ggml's Metal backend would be
# built and linked but never selected. The only Metal path is ZEROMOE_METAL's
# MPS matmul in kernels_cpu. ggml defaults GGML_METAL=ON on APPLE, so force it
# off explicitly (this also avoids the full-Xcode shader-compiler dependency).
set(GGML_METAL OFF CACHE BOOL "" FORCE)

# Revision of a ggml tree that ZeroMoE itself places in the build directory.
# A user-supplied ZEROMOE_GGML_ROOT is left empty so the provenance stamp reads
# that checkout instead of claiming the pinned commit.
set(_zeromoe_ggml_provenance_base "")
if(NOT ZEROMOE_GGML_ROOT)
    # Default: ggml/ from the pinned llama.cpp submodule (third_party/llama.cpp, commit ZEROMOE_GGML_COMMIT).
    # It is copied into the build tree before the patch series is applied, so the submodule is never modified.
    set(_zeromoe_ggml_src "${CMAKE_BINARY_DIR}/_deps/ggml-src")
    set(_zeromoe_ggml_submodule "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml")
    if(NOT EXISTS "${_zeromoe_ggml_src}/CMakeLists.txt")
        if(EXISTS "${_zeromoe_ggml_submodule}/CMakeLists.txt")
            message(STATUS "ZeroMoE: copying ggml from third_party/llama.cpp/ggml into the build tree")
            # The submodule can be checked out at any revision; record the one
            # that is actually copied rather than assuming the pin. Require its
            # own .git entry: a plain directory would otherwise resolve to the
            # enclosing ZeroMoE repository and misattribute this commit.
            if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/.git")
                execute_process(
                    COMMAND git -C "${CMAKE_SOURCE_DIR}/third_party/llama.cpp" rev-parse HEAD
                    OUTPUT_VARIABLE _zeromoe_ggml_provenance_base
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
            endif()
            file(COPY "${_zeromoe_ggml_submodule}/" DESTINATION "${_zeromoe_ggml_src}"
                 PATTERN ".git" EXCLUDE)
        else()
            # Submodule not initialised: fetch the same commit into the build tree.
            message(STATUS "ZeroMoE: third_party/llama.cpp missing; fetching ${ZEROMOE_GGML_COMMIT} ...")
            set(_zeromoe_fetch "${CMAKE_BINARY_DIR}/_deps/llama-fetch")
            file(MAKE_DIRECTORY "${_zeromoe_fetch}")
            file(REMOVE_RECURSE "${_zeromoe_fetch}")
            file(MAKE_DIRECTORY "${_zeromoe_fetch}")
            # Shallow, blob-less, sparse: only ggml/ is downloaded (about 5 MB, not the 390 MB whole tree).
            foreach(_cmd "init -q"
                          "remote add origin https://github.com/ggml-org/llama.cpp"
                          "config extensions.partialClone origin"
                          "config remote.origin.promisor true"
                          "config remote.origin.partialclonefilter blob:none"
                          "sparse-checkout init --no-cone"
                          "sparse-checkout set /ggml/"
                          "fetch -q --depth 1 --filter=blob:none origin ${ZEROMOE_GGML_COMMIT}"
                          "checkout -q FETCH_HEAD")
                separate_arguments(_args UNIX_COMMAND "${_cmd}")
                execute_process(COMMAND git ${_args} WORKING_DIRECTORY "${_zeromoe_fetch}"
                    RESULT_VARIABLE _rc ERROR_VARIABLE _err OUTPUT_QUIET)
                if(NOT _rc EQUAL 0)
                    message(FATAL_ERROR
                        "ggml source not found: third_party/llama.cpp is empty and the fetch failed (${_err}). "
                        "Run: scripts/init_ggml.sh (fetches only ggml/, about 5 MB), or set ZEROMOE_GGML_ROOT.")
                endif()
            endforeach()
            set(_zeromoe_ggml_provenance_base "${ZEROMOE_GGML_COMMIT}")
            file(COPY "${_zeromoe_fetch}/ggml/" DESTINATION "${_zeromoe_ggml_src}")
            endif()
        endif()
    # Reconfiguring reuses the existing copy, so fall back to the documented
    # pin when the creating pass did not record a revision.
    if(NOT _zeromoe_ggml_provenance_base)
        set(_zeromoe_ggml_provenance_base "${ZEROMOE_GGML_COMMIT}")
    endif()
    set(ZEROMOE_GGML_ROOT "${_zeromoe_ggml_src}")
endif()

# Apply ZeroMoE's ggml patch series (patches/README.md).  Idempotent:
# already-applied patches are detected by a reverse apply check.
# Link an already-built ggml instead of compiling it in-tree. The prebuilt tree must come
# from the same ZEROMOE_GGML_ROOT (its headers are used) and ggml patches are NOT re-applied.
set(ZEROMOE_GGML_PREBUILT_DIR "" CACHE PATH "Directory holding prebuilt libggml*.so (must include ZeroMoE patches)")
if(ZEROMOE_GGML_PREBUILT_DIR)
    foreach(_lib ggml ggml-base ggml-cpu)
        add_library(${_lib} SHARED IMPORTED GLOBAL)
        set_target_properties(${_lib} PROPERTIES
            IMPORTED_LOCATION "${ZEROMOE_GGML_PREBUILT_DIR}/src/lib${_lib}.so"
            INTERFACE_INCLUDE_DIRECTORIES "${ZEROMOE_GGML_ROOT}/include")
    endforeach()
    set_property(TARGET ggml PROPERTY INTERFACE_LINK_LIBRARIES "ggml-cpu;ggml-base")
    set_property(TARGET ggml-cpu PROPERTY INTERFACE_LINK_LIBRARIES "ggml-base")
    add_library(ggml-cuda SHARED IMPORTED GLOBAL)
    set_target_properties(ggml-cuda PROPERTIES
        IMPORTED_LOCATION "${ZEROMOE_GGML_PREBUILT_DIR}/src/ggml-cuda/libggml-cuda.so"
        INTERFACE_INCLUDE_DIRECTORIES "${ZEROMOE_GGML_ROOT}/include"
        INTERFACE_LINK_LIBRARIES "ggml-base")
    if(CMAKE_NM)
        set(_zeromoe_prebuilt_nm "${CMAKE_NM}")
    else()
        find_program(_zeromoe_prebuilt_nm NAMES nm llvm-nm REQUIRED)
    endif()
    execute_process(
        COMMAND "${_zeromoe_prebuilt_nm}" -D
                "${ZEROMOE_GGML_PREBUILT_DIR}/src/libggml-base.so"
        RESULT_VARIABLE _zeromoe_base_nm_rc
        OUTPUT_VARIABLE _zeromoe_base_symbols
        ERROR_QUIET)
    string(FIND "${_zeromoe_base_symbols}"
        "ggml_backend_sched_early_cpu_supported" _zeromoe_sched_hook_pos)
    if(NOT _zeromoe_base_nm_rc EQUAL 0 OR _zeromoe_sched_hook_pos EQUAL -1)
        message(FATAL_ERROR
            "ZeroMoE: prebuilt GGML lacks the required host-node scheduler hook "
            "ggml_backend_sched_early_cpu_supported; rebuild it with scripts/build_ggml.sh")
    endif()
    execute_process(
        COMMAND "${_zeromoe_prebuilt_nm}" -D
                "${ZEROMOE_GGML_PREBUILT_DIR}/src/ggml-cuda/libggml-cuda.so"
        RESULT_VARIABLE _zeromoe_cuda_nm_rc
        OUTPUT_VARIABLE _zeromoe_cuda_symbols
        ERROR_QUIET)
    string(FIND "${_zeromoe_cuda_symbols}"
        "zeromoe_qwen4exp_cuda_host_node_enqueue" _zeromoe_cuda_hook_pos)
    if(NOT _zeromoe_cuda_nm_rc EQUAL 0 OR _zeromoe_cuda_hook_pos EQUAL -1)
        message(FATAL_ERROR
            "ZeroMoE: prebuilt ggml-cuda lacks the required host-node bridge hook "
            "zeromoe_qwen4exp_cuda_host_node_enqueue; rebuild it with scripts/build_ggml.sh")
    endif()
    message(STATUS "ZeroMoE: linking PREBUILT ggml from ${ZEROMOE_GGML_PREBUILT_DIR} (no compile or patch; libraries must already include ZeroMoE patches)")
else()
    include(cmake/ZeroMoEGgmlPatches.cmake)
    zeromoe_apply_ggml_patches("${ZEROMOE_GGML_ROOT}")
    # The common build-tree copy has no .git directory. Without an
    # explicit revision, ggml's version probe can walk up to ZeroMoE's
    # repository and stamp the application commit as GGML_COMMIT.
    set(_zeromoe_ggml_build_commit "")
    if(EXISTS "${ZEROMOE_GGML_ROOT}/.git")
        execute_process(
            COMMAND git -C "${ZEROMOE_GGML_ROOT}" rev-parse --short HEAD
            OUTPUT_VARIABLE _zeromoe_ggml_build_commit
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
    endif()
    if(NOT _zeromoe_ggml_build_commit AND ZEROMOE_GGML_COMMIT)
        set(_zeromoe_ggml_build_commit "${ZEROMOE_GGML_COMMIT}")
    endif()
    if(NOT _zeromoe_ggml_build_commit)
        set(_zeromoe_ggml_build_commit "unknown")
    endif()
    set(GGML_BUILD_COMMIT "${_zeromoe_ggml_build_commit}")
    message(STATUS "ZeroMoE: GGML source revision=${GGML_BUILD_COMMIT}")
    add_subdirectory("${ZEROMOE_GGML_ROOT}" ggml-build)
    if(APPLE)
        # The patched scheduler references these optional engine hooks weakly and checks them for null. ELF linkers
        # accept that; Apple's needs to be told that they may stay undefined. PUBLIC: with a static ggml it is the
        # final executable that is linked against them.
        target_link_options(ggml-base PUBLIC
            "LINKER:-U,_zeromoe_ggml_sched_early_cpu"
            "LINKER:-U,_zeromoe_ggml_sched_early_cpu_pregate")
    endif()
endif()
message(STATUS "ZeroMoE: using ggml at ${ZEROMOE_GGML_ROOT}")

add_executable(inkling2_moe_test tests/test_inkling2_moe_ggml.cpp)
target_include_directories(inkling2_moe_test PRIVATE models/graph models/base)
target_link_libraries(inkling2_moe_test PRIVATE ggml)
add_test(NAME inkling2_moe COMMAND inkling2_moe_test)

add_executable(nemochonk_activation_test tests/test_nemochonk_activation.cpp)
target_include_directories(nemochonk_activation_test PRIVATE models/graph models/base)
target_link_libraries(nemochonk_activation_test PRIVATE ggml)
add_test(NAME nemochonk_activation COMMAND nemochonk_activation_test)

add_executable(inkling2_layer_test tests/test_inkling2_layer.cpp)
target_include_directories(inkling2_layer_test PRIVATE models/base)
target_link_libraries(inkling2_layer_test PRIVATE ggml)
add_test(NAME inkling2_layer COMMAND inkling2_layer_test)

add_executable(inkling2_attention_test tests/test_inkling2_attention.cpp)
target_include_directories(inkling2_attention_test PRIVATE models/base)
target_link_libraries(inkling2_attention_test PRIVATE ggml)
add_test(NAME inkling2_attention COMMAND inkling2_attention_test)

add_executable(inkling2_stack_test tests/test_inkling2_stack.cpp)
target_include_directories(inkling2_stack_test PRIVATE models/base models/graph memory core backends/cpu)
target_link_libraries(inkling2_stack_test PRIVATE ggml)
add_test(NAME inkling2_stack COMMAND inkling2_stack_test)

add_executable(inkling2_layer0_reference EXCLUDE_FROM_ALL tests/inkling2_layer0_reference.cpp)
target_include_directories(inkling2_layer0_reference PRIVATE models/base models/graph memory core backends/cpu)
target_link_libraries(inkling2_layer0_reference PRIVATE ggml)

if(GGML_CUDA)
    add_executable(inkling2_fattn_test EXCLUDE_FROM_ALL tests/test_inkling2_fattn.cpp)
    target_link_libraries(inkling2_fattn_test PRIVATE ggml ggml-cuda)
    add_executable(inkling2_bf16_matvec_test EXCLUDE_FROM_ALL tests/test_inkling2_bf16_matvec.cpp)
    target_link_libraries(inkling2_bf16_matvec_test PRIVATE ggml ggml-cuda)
    add_executable(inkling2_head_precision_test EXCLUDE_FROM_ALL tests/test_inkling2_head_precision.cpp)
    target_link_libraries(inkling2_head_precision_test PRIVATE ggml ggml-cuda)
    add_executable(inkling2_q8_policy_test EXCLUDE_FROM_ALL tests/test_inkling2_q8_policy.cpp)
    target_link_libraries(inkling2_q8_policy_test PRIVATE ggml ggml-cuda)
endif()

# ggml-quants.h lives in ggml/src/, not in the public include/ directory.
# Expose it to our bridge translation unit.
set(ZEROMOE_GGML_SRC_DIR "${ZEROMOE_GGML_ROOT}/src")

# ---------------------------------------------------------------------------
# Common include path
# ---------------------------------------------------------------------------
# Source layout (core/ memory/ models/* backends/* kernels/*): every header directory is on
# the include path, so sources keep flat `#include "name.hpp"` lines and a file can move
# between these directories without touching its includes. File names are unique across
# them (checked by layout_map.py).
set(ZEROMOE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/net
    ${CMAKE_CURRENT_SOURCE_DIR}/memory
    ${CMAKE_CURRENT_SOURCE_DIR}/models/base
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph
    ${CMAKE_CURRENT_SOURCE_DIR}/models/qwen
    ${CMAKE_CURRENT_SOURCE_DIR}/models/glm
    ${CMAKE_CURRENT_SOURCE_DIR}/models/mimo
    ${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek
    ${CMAKE_CURRENT_SOURCE_DIR}/models/spec
    ${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu
    ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/backends/ggml)
include_directories(${ZEROMOE_INCLUDE_DIRS})

# ---------------------------------------------------------------------------
# net/: two-node pipeline cluster transport (docs/design/cluster-pipeline.md).
# Host-only (POSIX sockets, no CUDA/ggml), so it builds and tests on any Linux host.
# ---------------------------------------------------------------------------
# epoll/eventfd/io_uring make this Linux-only; other platforms build without cluster mode.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(ZEROMOE_CLUSTER ON)
    set(ZEROMOE_NET_LIB zeromoe_net)
    set(ZEROMOE_CLUSTER_NET_SRC core/cluster_range_net.cpp)
    set(ZEROMOE_REMOTE_LANE_SRC models/qwen/remote_expert_lane.cpp)
else()
    set(ZEROMOE_CLUSTER OFF)
    set(ZEROMOE_NET_LIB "")
    set(ZEROMOE_CLUSTER_NET_SRC core/cluster_unavailable.cpp)
    set(ZEROMOE_REMOTE_LANE_SRC models/qwen/remote_expert_lane_unavailable.cpp)
    message(STATUS "ZeroMoE: two-node cluster mode is Linux-only; building without it")
endif()
if(ZEROMOE_CLUSTER)
add_library(zeromoe_net STATIC
    net/cluster_protocol.cpp
    net/tcp_socket.cpp
    net/cluster_link.cpp
    net/cluster_session.cpp
    net/proactor.cpp
    net/async_link.cpp
    net/async_worker.cpp
    net/phase_trace.cpp
    net/uring.cpp)
target_include_directories(zeromoe_net PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/net)
target_link_libraries(zeromoe_net PUBLIC Threads::Threads)
if(GGML_CUDA)
add_executable(expert_worker tools/expert_worker.cpp)
target_link_libraries(expert_worker PRIVATE ggml ggml-cuda zeromoe_net)
endif()
add_executable(cluster_link_test tools/cluster_link_test.cpp)
target_link_libraries(cluster_link_test PRIVATE zeromoe_net)
add_executable(cluster_net_test tests/test_cluster_net.cpp)
target_link_libraries(cluster_net_test PRIVATE zeromoe_net)
add_test(NAME cluster_net COMMAND cluster_net_test)
set_tests_properties(cluster_net PROPERTIES TIMEOUT 120 LABELS "cluster loopback")
add_executable(cluster_dod_test tests/test_cluster_dod.cpp)
target_link_libraries(cluster_dod_test PRIVATE zeromoe_net)
add_test(NAME cluster_dod COMMAND cluster_dod_test)
set_tests_properties(cluster_dod PROPERTIES TIMEOUT 120 LABELS "cluster loopback")
# Replaces operator new to count allocations: keep it out of sanitizer builds.
add_executable(cluster_alloc_test tests/test_cluster_alloc.cpp)
target_link_libraries(cluster_alloc_test PRIVATE zeromoe_net)
add_test(NAME cluster_alloc COMMAND cluster_alloc_test)
set_tests_properties(cluster_alloc PROPERTIES TIMEOUT 120 LABELS "cluster loopback")
add_executable(cluster_coro_test tests/test_cluster_coro.cpp)
target_link_libraries(cluster_coro_test PRIVATE zeromoe_net)
add_test(NAME cluster_coro COMMAND cluster_coro_test)
set_tests_properties(cluster_coro PROPERTIES TIMEOUT 180 LABELS "cluster loopback")
add_executable(cluster_virtual_test tests/test_cluster_virtual.cpp)
target_link_libraries(cluster_virtual_test PRIVATE zeromoe_net)
add_test(NAME cluster_virtual COMMAND cluster_virtual_test)
set_tests_properties(cluster_virtual PROPERTIES TIMEOUT 120 LABELS "cluster loopback")
add_executable(cluster_phase_test tests/test_cluster_phase.cpp)
target_link_libraries(cluster_phase_test PRIVATE zeromoe_net)
add_test(NAME cluster_phase COMMAND cluster_phase_test)
set_tests_properties(cluster_phase PROPERTIES TIMEOUT 120 LABELS "cluster loopback")
add_executable(cluster_session_test tests/test_cluster_session.cpp)
target_link_libraries(cluster_session_test PRIVATE zeromoe_net)
add_test(NAME cluster_session COMMAND cluster_session_test)
set_tests_properties(cluster_session PROPERTIES TIMEOUT 180 LABELS "cluster loopback")
endif()

# ---------------------------------------------------------------------------
# Full engine build (Linux + CUDA Toolkit)
# ---------------------------------------------------------------------------
if(GGML_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    find_package(CUDAToolkit REQUIRED)
    # Provenance is mandatory for the CUDA engine binary: performance and
    # rollout records must identify the exact source and GGML snapshot.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_provenance.py"
                snapshot --repo "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE _zeromoe_snapshot_result
        OUTPUT_VARIABLE _zeromoe_source_snapshot
        ERROR_VARIABLE _zeromoe_snapshot_error
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _zeromoe_snapshot_result EQUAL 0)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
            message(FATAL_ERROR
                "Could not snapshot source for build provenance: this source tree has no .git directory.\n"
                "CUDA builds require a git checkout. Clone the repository with git instead of "
                "building from a GitHub ZIP archive or an exported tarball.\n"
                "Original error: ${_zeromoe_snapshot_error}")
        endif()
        message(FATAL_ERROR "Could not snapshot source for build provenance: ${_zeromoe_snapshot_error}")
    endif()
    string(JSON ZEROMOE_CONFIGURED_SOURCE_COMMIT GET "${_zeromoe_source_snapshot}" source_commit)
    string(JSON ZEROMOE_CONFIGURED_SOURCE_SNAPSHOT_SHA256 GET "${_zeromoe_source_snapshot}" source_snapshot_sha256)

    # Engine executable
    # CUDA kernel sources (cuda/*.cu) and the GPU Qwen MoE backend
    # (models/qwen/qwen_moe.cpp, "compiled into the main zeromoe binary (CUDA
    # builds only)" per its own header comment) were not referenced by
    # ANY target here -- zeromoe/zeromoe_tests linked without them and
    # failed at link time with undefined references to every launch_*
    # kernel wrapper (cuda_manager.hpp) and QwenMoEBackend's vtable. Shared
    # between both executables the same way models/base/model_factory.cpp
    # already is, since both need the identical GPU dispatch surface.
    # Without fused multiply-add the key codec picks the same codes as the host and ggml on near-ties.
    set_source_files_properties(kernels/models/dsv41_kv_codec.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
    set(ZEROMOE_CUDA_SRCS
        kernels/math/attn_score_softmax.cu
        kernels/math/zm_lane_export.cu
        kernels/models/dsv4_score_softmax.cu
        kernels/models/dsv41_head_attention.cu
        kernels/models/dspark_keep_warm.cu
        kernels/models/dsv41_payload_copy.cu
        kernels/models/dsv41_indexer_score.cu
        kernels/models/dsv41_kv_codec.cu
        kernels/quant/dequant_bf16.cu
        kernels/math/expert_accum.cu
        kernels/math/expert_activation.cu
        kernels/math/gdn_conv1d.cu
        kernels/models/glm5next_kda.cu
        kernels/models/glm5next_router.cu
        kernels/math/ggml_moe_pack.cu
        kernels/quant/iq1_dequant.cu
        kernels/quant/iq2_matmul.cu
        kernels/quant/iq3_matmul.cu
        kernels/quant/iq4xs_matmul.cu
        kernels/quant/kquant_matmul.cu
        kernels/math/matmul.cu
        kernels/math/mla_attention.cu
        kernels/quant/mxfp4_matmul.cu
        kernels/quant/q5_1_matmul.cu
        kernels/models/qwen4exp_hc_q8.cu
        kernels/models/qwen_stage_kernels.cu
        kernels/quant/q8_0_matmul.cu
        kernels/quant/q2_0_matmul.cu
        kernels/math/rmsnorm.cu
        kernels/quant/wuv_int8_dequant.cu
    )
    # The Layer-13 predictive staging spike is an optional worktree feature.
    # Keep a master checkout buildable when its files are absent, while still
    # compiling them automatically on the preserved spike branch.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/qwen4exp_layer13_staging.cu")
        list(APPEND ZEROMOE_CUDA_SRCS cuda/qwen4exp_layer13_staging.cu)
    endif()

    set(ZEROMOE_OPTIONAL_SRCS)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/qwen4exp_layer13_staging.cpp")
        list(APPEND ZEROMOE_OPTIONAL_SRCS src/qwen4exp_layer13_staging.cpp)
    endif()

    add_executable(zeromoe
        core/main.cpp
        core/engine_runner.cpp
        core/engine_runner_facts.cpp
        core/hardware_facts.cpp
        core/auto_setup.cpp
        core/engine_runner_model.cpp
        core/engine_runner_cache.cpp
        core/engine_runner_dense.cpp
        core/engine_runner_ram.cpp
        core/engine_runner_preload.cpp
        core/engine_runner_session.cpp
        core/cluster_range_driver.cpp
        core/dsv41_verify_driver.cpp
        ${ZEROMOE_CLUSTER_NET_SRC}
        models/deepseek/dspark_draft.cpp
        models/qwen/dflash2_draft.cpp
        core/engine_runner_api.cpp
        core/perf_report_summary.cpp
        core/perf_report_dump_a.cpp
        core/perf_report_dump_b.cpp
        core/perf_report_stats.cpp
        core/execution_layer.cpp
        backends/cpu/cpu_dense.cpp
        backends/cpu/cpu_engine.cpp
        backends/cpu/cpu_forward.cpp
        backends/cpu/cpu_model_backend.cpp
        models/qwen/cpu_qwen_moe.cpp
        models/qwen/cpu_qwen4exp.cpp
        memory/scratch_buffers.cpp
        backends/cuda/cuda_kernel_dispatcher.cpp
        core/gpu_expert_executor.cpp
        core/cpu_expert_executor.cpp
        core/cpu_stage_profile.cpp
        core/moe_router.cpp
        core/moe_pipeline.cpp
        core/moe_pipeline_orchestrator.cpp
        core/moe_router_service.cpp
        core/prefill_warmup_manager.cpp
        core/batched_dispatch_pipeline.cpp
        core/token_dispatch_pipeline.cpp
        core/shared_expert_executor.cpp
        ${ZEROMOE_OPTIONAL_SRCS}
        core/attention_layer.cpp
        models/base/graph_initializer.cpp
        core/hyper_connections.cpp
        models/qwen/ple_ngram.cpp
        models/base/safetensors_adapter.cpp
        models/deepseek/deepseek41_engram.cpp
        core/gpu_topology.cpp
        backends/cpu/ggml_dequant.cpp
        backends/cpu/ggml_grids.cpp
        backends/ggml/ggml_moe_backend.cpp
        models/graph/ggml_moe_graph_builder.cpp
        models/graph/mtp_graph_runtime.cpp
        models/qwen/qwen4exp_mtp_graph.cpp
        models/glm/glm5next_mtp_graph.cpp
        models/glm/glm_dflash2_graph.cpp
        backends/ggml/ggml_moe_transfer_manager.cpp
        backends/ggml/ggml_moe_runner.cpp
        backends/ggml/ggml_router_runner.cpp
        models/qwen/ggml_qwen_shared_runner.cpp
        models/qwen/qwen_cpu_offload_ring.cpp
        models/qwen/ggml_qwen_decode_scheduler.cpp
        models/qwen/ggml_qwen_cpu_moe.cpp
        models/qwen/ggml_qwen4exp_graph.cpp
        models/qwen/ggml_qwen4exp_graph_arena.cpp
        models/qwen/ggml_qwen4exp_graph_build_blocks.cpp
        models/qwen/ggml_qwen4exp_graph_build.cpp
        models/qwen/ggml_qwen4exp_graph_build_moe.cpp
        models/qwen/ggml_qwen4exp_graph_decode_prepare.cpp
        models/qwen/ggml_qwen4exp_graph_diag.cpp
        models/qwen/ggml_qwen4exp_graph_checkpoint.cpp
        models/qwen/ggml_qwen4exp_graph_expert_bind.cpp
        models/qwen/ggml_qwen4exp_graph_host_node.cpp
        models/qwen/ggml_qwen4exp_graph_placement.cpp
        models/qwen/ggml_qwen4exp_graph_run.cpp
        models/qwen/ggml_qwen4exp_graph_window.cpp
        models/qwen/qwen4exp_qsa.cpp
        models/qwen/ggml_qwen4exp_graph_promote.cpp
        models/qwen/ggml_qwen4exp_graph_cpu_copies.cpp
        models/qwen/cold_ffn_fused.cpp
        backends/cpu/iq2_planes.cpp
        ${ZEROMOE_REMOTE_LANE_SRC}
        models/qwen/ggml_qwen4exp_graph_settings.cpp
        models/glm/ggml_glm5next_graph.cpp
        models/glm/ggml_glm5next_graph_arena.cpp
        models/glm/ggml_glm5next_graph_build.cpp
        models/glm/ggml_glm5next_graph_build_blocks.cpp
        models/glm/ggml_glm5next_graph_decode.cpp
        models/glm/ggml_glm5next_graph_nextn.cpp
        models/glm/ggml_bailingmoe3_graph.cpp
        models/glm/ggml_glm5next_graph_offload.cpp
        models/glm/ggml_glm5next_graph_partial.cpp
        models/glm/ggml_glm5next_graph_promote.cpp
        models/glm/ggml_glm5next_graph_run.cpp
        models/glm/ggml_glm5next_graph_settings.cpp
        models/glm/ggml_glm5next_graph_stage.cpp
        models/glm/ggml_glm5next_graph_weights.cpp
        models/graph/ggml_graph_vram_headroom.cpp
        models/deepseek/ggml_deepseek_v41_graph.cpp
        models/deepseek/ggml_deepseek_v41_graph_decode.cpp
        backends/ggml/ggml_hc_backend.cpp
        backends/ggml/ggml_gdn_proj_backend.cpp
        models/glm/ggml_glm5next_proj_backend.cpp
        core/spec_tokens.cpp
        core/qwen4exp_graph_mtp.cpp
        core/glm_graph_mtp.cpp
        core/nemochonk_graph_mtp.cpp
        core/glm_graph_dflash2.cpp
        backends/cpu/kernels_cpu.cpp
        models/qwen/qwen_moe.cpp
        models/base/model_factory.cpp
        models/base/family_ops.cpp
        models/mimo/ggml_mimo2_graph.cpp
        models/base/inkling2_graph.cpp
        models/base/minicpm5_graph.cpp
        models/base/nemochonk_graph.cpp
        models/base/nemochonk_mtp_graph.cpp
        models/base/inkling2_dspark.cpp
        models/graph/full_graph_models.cpp
        models/graph/prefill_stream.cpp
        ${ZEROMOE_CUDA_SRCS}
    )
    target_include_directories(zeromoe PRIVATE
        ${ZEROMOE_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/models
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    )
    target_compile_options(zeromoe PRIVATE ${ZEROMOE_AVX512_FLAGS})
    target_compile_definitions(zeromoe PRIVATE
        ZEROMOE_BUILD_TYPE="$<CONFIG>"
        ${ZEROMOE_VERSION_DEFINITIONS})
    set_target_properties(zeromoe PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    target_link_libraries(zeromoe PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(zeromoe PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(zeromoe PRIVATE ggml ${ZEROMOE_NET_LIB})
    zeromoe_enable_inkling_tokenizer(zeromoe PRIVATE)
    if(ZEROMOE_USE_GGML_CUDA)
        target_link_libraries(zeromoe PRIVATE ggml-cuda)
        # Gates backends/ggml/ggml_moe_backend.hpp's real implementation. Without
        # it that file still compiles, but every entry point returns false
        # and execution_layer.cpp falls back to its own dispatch.
        target_compile_definitions(zeromoe PRIVATE ZEROMOE_USE_GGML_CUDA=1)
    endif()
    target_include_directories(zeromoe PRIVATE ${ZEROMOE_GGML_SRC_DIR})
    if(ZEROMOE_USE_GGML_CUDA)
        target_include_directories(zeromoe PRIVATE ${ZEROMOE_GGML_SRC_DIR}/src)
    endif()

    # Engine DSpark draft replayed over a target feature dump (acceptance + per-pass timing).
    add_executable(dspark_replay tools/dspark_replay.cpp models/deepseek/dspark_draft.cpp
        kernels/models/dspark_keep_warm.cu)

    add_executable(dflash2_replay tools/dflash2_replay.cpp models/qwen/dflash2_draft.cpp)
    target_include_directories(dflash2_replay PRIVATE core memory models/qwen models/deepseek models/graph models/spec ${ZEROMOE_GGML_SRC_DIR})
    target_link_libraries(dflash2_replay PRIVATE ggml ggml-cuda CUDA::cudart)
    target_include_directories(dspark_replay PRIVATE core memory models/deepseek models/graph models/spec ${ZEROMOE_GGML_SRC_DIR})
    target_link_libraries(dspark_replay PRIVATE ggml ggml-cuda CUDA::cudart)

    # Native test harness
    add_executable(zeromoe_tests
        tests/native/main_test.cpp
        tests/native/tests_basic_cuda.cpp
        tests/native/tests_cpu_quant.cpp
        tests/native/tests_dspark.cpp
        tests/native/tests_cpu_moe.cpp
        tests/native/tests_gpu_attention.cpp
        tests/native/tests_quant_proto.cpp
        tests/native/tests_expert_cache.cpp
        tests/native/tests_gpu_kernels.cpp
        tests/native/tests_config.cpp
        core/execution_layer.cpp
        memory/scratch_buffers.cpp
        backends/cuda/cuda_kernel_dispatcher.cpp
        core/gpu_expert_executor.cpp
        core/cpu_expert_executor.cpp
        core/cpu_stage_profile.cpp
        core/moe_router.cpp
        core/moe_pipeline.cpp
        core/moe_pipeline_orchestrator.cpp
        core/moe_router_service.cpp
        core/prefill_warmup_manager.cpp
        core/batched_dispatch_pipeline.cpp
        core/token_dispatch_pipeline.cpp
        core/shared_expert_executor.cpp
        ${ZEROMOE_OPTIONAL_SRCS}
        core/attention_layer.cpp
        models/base/graph_initializer.cpp
        core/hyper_connections.cpp
        models/qwen/ple_ngram.cpp
        models/deepseek/deepseek41_engram.cpp
        core/gpu_topology.cpp
        backends/cpu/ggml_dequant.cpp
        backends/cpu/ggml_grids.cpp
        backends/ggml/ggml_moe_backend.cpp
        models/graph/ggml_moe_graph_builder.cpp
        models/graph/mtp_graph_runtime.cpp
        models/qwen/qwen4exp_mtp_graph.cpp
        models/glm/glm5next_mtp_graph.cpp
        models/glm/glm_dflash2_graph.cpp
        backends/ggml/ggml_moe_transfer_manager.cpp
        backends/ggml/ggml_moe_runner.cpp
        backends/ggml/ggml_router_runner.cpp
        models/qwen/ggml_qwen_shared_runner.cpp
        models/qwen/qwen_cpu_offload_ring.cpp
        models/qwen/ggml_qwen_decode_scheduler.cpp
        models/qwen/ggml_qwen_cpu_moe.cpp
        models/qwen/ggml_qwen4exp_graph.cpp
        models/qwen/ggml_qwen4exp_graph_arena.cpp
        models/qwen/ggml_qwen4exp_graph_build_blocks.cpp
        models/qwen/ggml_qwen4exp_graph_build.cpp
        models/qwen/ggml_qwen4exp_graph_build_moe.cpp
        models/qwen/ggml_qwen4exp_graph_decode_prepare.cpp
        models/qwen/ggml_qwen4exp_graph_diag.cpp
        models/qwen/ggml_qwen4exp_graph_checkpoint.cpp
        models/qwen/ggml_qwen4exp_graph_expert_bind.cpp
        models/qwen/ggml_qwen4exp_graph_host_node.cpp
        models/qwen/ggml_qwen4exp_graph_placement.cpp
        models/qwen/ggml_qwen4exp_graph_run.cpp
        models/qwen/ggml_qwen4exp_graph_window.cpp
        models/qwen/qwen4exp_qsa.cpp
        models/qwen/ggml_qwen4exp_graph_promote.cpp
        models/qwen/ggml_qwen4exp_graph_cpu_copies.cpp
        models/qwen/cold_ffn_fused.cpp
        backends/cpu/iq2_planes.cpp
        ${ZEROMOE_REMOTE_LANE_SRC}
        models/qwen/ggml_qwen4exp_graph_settings.cpp
        models/glm/ggml_glm5next_graph.cpp
        models/glm/ggml_glm5next_graph_arena.cpp
        models/glm/ggml_glm5next_graph_build.cpp
        models/glm/ggml_glm5next_graph_build_blocks.cpp
        models/glm/ggml_glm5next_graph_decode.cpp
        models/glm/ggml_glm5next_graph_nextn.cpp
        models/glm/ggml_bailingmoe3_graph.cpp
        models/glm/ggml_glm5next_graph_offload.cpp
        models/glm/ggml_glm5next_graph_partial.cpp
        models/glm/ggml_glm5next_graph_promote.cpp
        models/glm/ggml_glm5next_graph_run.cpp
        models/glm/ggml_glm5next_graph_settings.cpp
        models/glm/ggml_glm5next_graph_stage.cpp
        models/glm/ggml_glm5next_graph_weights.cpp
        models/graph/ggml_graph_vram_headroom.cpp
        models/deepseek/ggml_deepseek_v41_graph.cpp
        models/deepseek/ggml_deepseek_v41_graph_decode.cpp
        backends/ggml/ggml_hc_backend.cpp
        backends/ggml/ggml_gdn_proj_backend.cpp
        models/glm/ggml_glm5next_proj_backend.cpp
        core/spec_tokens.cpp
        core/qwen4exp_graph_mtp.cpp
        models/qwen/dflash2_draft.cpp
        core/glm_graph_mtp.cpp
        core/nemochonk_graph_mtp.cpp
        core/glm_graph_dflash2.cpp
        backends/cpu/kernels_cpu.cpp
        models/qwen/qwen_moe.cpp
        models/base/model_factory.cpp
        models/base/family_ops.cpp
        models/mimo/ggml_mimo2_graph.cpp
        models/base/inkling2_graph.cpp
        models/base/minicpm5_graph.cpp
        models/base/nemochonk_graph.cpp
        models/base/nemochonk_mtp_graph.cpp
        models/base/inkling2_dspark.cpp
        models/base/safetensors_adapter.cpp
        models/graph/full_graph_models.cpp
        models/graph/prefill_stream.cpp
        ${ZEROMOE_CUDA_SRCS}
    )
    target_include_directories(zeromoe_tests PRIVATE
        ${ZEROMOE_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/models
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    )
    target_compile_options(zeromoe_tests PRIVATE ${ZEROMOE_AVX512_FLAGS})
    set_target_properties(zeromoe_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(zeromoe_tests PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(zeromoe_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(zeromoe_tests PRIVATE ggml ${ZEROMOE_NET_LIB})
    zeromoe_enable_inkling_tokenizer(zeromoe_tests PRIVATE)
    if(ZEROMOE_USE_GGML_CUDA)
        target_link_libraries(zeromoe_tests PRIVATE ggml-cuda)
        target_compile_definitions(zeromoe_tests PRIVATE ZEROMOE_USE_GGML_CUDA=1)
    endif()
    target_include_directories(zeromoe_tests PRIVATE ${ZEROMOE_GGML_SRC_DIR})
    if(ZEROMOE_USE_GGML_CUDA)
        target_include_directories(zeromoe_tests PRIVATE ${ZEROMOE_GGML_SRC_DIR}/src)
    endif()

    if(ZEROMOE_USE_GGML_CUDA)
        # Reuse engine linkage without changing its production entry point.
        get_target_property(MTP_ENGINE_SOURCES zeromoe SOURCES)
        list(REMOVE_ITEM MTP_ENGINE_SOURCES core/main.cpp)
        add_executable(qwen4exp_mtp_parity EXCLUDE_FROM_ALL
            tests/mtp/zeromoe_mtp_parity.cpp ${MTP_ENGINE_SOURCES})
        target_include_directories(qwen4exp_mtp_parity PRIVATE
            $<TARGET_PROPERTY:zeromoe,INCLUDE_DIRECTORIES>)
        target_compile_definitions(qwen4exp_mtp_parity PRIVATE
            $<TARGET_PROPERTY:zeromoe,COMPILE_DEFINITIONS>)
        target_compile_options(qwen4exp_mtp_parity PRIVATE
            $<TARGET_PROPERTY:zeromoe,COMPILE_OPTIONS>)
        target_link_libraries(qwen4exp_mtp_parity PRIVATE
            $<TARGET_PROPERTY:zeromoe,LINK_LIBRARIES>)
        set_target_properties(qwen4exp_mtp_parity PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
    endif()

    # Pure-header lifecycle contract test for the R2 strategy migration. It has
    # no ggml/GPU dependencies; build it explicitly with:
    #   cmake --build <build-dir> --target strategy_lifecycle_test
    add_executable(strategy_lifecycle_test EXCLUDE_FROM_ALL
        tests/test_strategy_lifecycle.cpp)
    target_include_directories(strategy_lifecycle_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/models/graph)

    # R2.1 gate: family graphs may not own expert execution.
    add_custom_target(moe_conformance
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_moe_conformance.sh
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        VERBATIM)

# CPU-only unit test for the shared Qwen router operation sequence. It uses
# tiny deterministic tensors; it does not load a GGUF or initialize CUDA.
add_executable(qwen_moe_router_unit_test EXCLUDE_FROM_ALL
    tests/test_qwen_moe_router_ggml.cpp)
target_include_directories(qwen_moe_router_unit_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/graph
    ${ZEROMOE_GGML_SRC_DIR})
target_link_libraries(qwen_moe_router_unit_test PRIVATE ggml)
add_test(NAME qwen_moe_router_unit COMMAND qwen_moe_router_unit_test)

# CPU-only dry-run for per-GPU dynamic VRAM slots and pinned-DDR dummy sources.
add_executable(vram_dynamic_slot_plan_test EXCLUDE_FROM_ALL
    tests/test_vram_dynamic_slot_plan.cpp)
target_include_directories(vram_dynamic_slot_plan_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME vram_dynamic_slot_plan COMMAND vram_dynamic_slot_plan_test)

# Finding a model's companion files by name.
add_executable(sidecar_files_test EXCLUDE_FROM_ALL tests/test_sidecar_files.cpp)
target_include_directories(sidecar_files_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME sidecar_files COMMAND sidecar_files_test)

# Expert surveys the automatic setup falls back to.
set_source_files_properties(core/auto_setup.cpp PROPERTIES COMPILE_DEFINITIONS "ZEROMOE_SURVEY_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data/usage\"")

# Automatic setup: the plan for described machines.
add_executable(auto_setup_test EXCLUDE_FROM_ALL tests/test_auto_setup.cpp)
target_include_directories(auto_setup_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME auto_setup COMMAND auto_setup_test)

    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(phase_alias_numerics_test EXCLUDE_FROM_ALL tests/test_phase_alias_numerics.cpp)
        target_include_directories(phase_alias_numerics_test PRIVATE ${ZEROMOE_GGML_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(phase_alias_numerics_test PRIVATE ggml ggml-cuda CUDA::cudart)
        add_executable(iq1m_mmq_numerics_test EXCLUDE_FROM_ALL tests/test_iq1m_mmq_numerics.cpp)
        target_include_directories(iq1m_mmq_numerics_test PRIVATE ${ZEROMOE_GGML_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(iq1m_mmq_numerics_test PRIVATE ggml ggml-cuda CUDA::cudart)
        add_executable(dsv41_reference_reduction_test EXCLUDE_FROM_ALL tests/test_dsv41_reference_reduction.cpp)
        target_include_directories(dsv41_reference_reduction_test PRIVATE models/graph ${ZEROMOE_GGML_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(dsv41_reference_reduction_test PRIVATE ggml ggml-cuda CUDA::cudart)
        add_test(NAME dsv41_reference_reduction COMMAND dsv41_reference_reduction_test)
    add_executable(real_tensor_numerics_test EXCLUDE_FROM_ALL tests/test_real_tensor_numerics.cpp)
    target_include_directories(real_tensor_numerics_test PRIVATE ${ZEROMOE_GGML_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(real_tensor_numerics_test PRIVATE ggml ggml-cuda CUDA::cudart)
    endif()
    add_executable(layer_plan_test EXCLUDE_FROM_ALL tests/test_layer_plan.cpp)
    target_include_directories(layer_plan_test PRIVATE ${ZEROMOE_INCLUDE_DIRS}
        ${ZEROMOE_GGML_SRC_DIR})
    target_include_directories(layer_plan_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(layer_plan_test PRIVATE ZEROMOE_USE_GGML_CUDA=1)
    target_link_libraries(layer_plan_test PRIVATE ggml CUDA::cudart)
    add_executable(quant_table_test EXCLUDE_FROM_ALL tests/test_quant_table.cpp)
    target_include_directories(quant_table_test PRIVATE ${ZEROMOE_INCLUDE_DIRS}
        ${ZEROMOE_GGML_SRC_DIR})
    target_link_libraries(quant_table_test PRIVATE ggml)
    add_executable(cold_ffn_fused_test EXCLUDE_FROM_ALL tests/test_cold_ffn_fused.cpp
        models/qwen/cold_ffn_fused.cpp backends/cpu/iq2_planes.cpp)
    target_include_directories(cold_ffn_fused_test PRIVATE models/qwen backends/cpu ${ZEROMOE_GGML_SRC_DIR}
        ${ZEROMOE_GGML_SRC_DIR}/../include)
    target_link_libraries(cold_ffn_fused_test PRIVATE ggml)
    add_executable(cpu_expert_copies_test EXCLUDE_FROM_ALL tests/test_cpu_expert_copies.cpp backends/cpu/iq2_planes.cpp)
    target_include_directories(cpu_expert_copies_test PRIVATE memory backends/cpu ${ZEROMOE_GGML_SRC_DIR}/../include)
    target_link_libraries(cpu_expert_copies_test PRIVATE ggml)
    add_executable(iq2_planes_test EXCLUDE_FROM_ALL tests/test_iq2_planes.cpp backends/cpu/iq2_planes.cpp)
    target_include_directories(iq2_planes_test PRIVATE backends/cpu ${ZEROMOE_GGML_SRC_DIR}/../include)
    target_link_libraries(iq2_planes_test PRIVATE ggml)
    target_include_directories(graph_settings_test PRIVATE ${ZEROMOE_INCLUDE_DIRS})
    add_executable(resident_memory_policy_test EXCLUDE_FROM_ALL tests/test_resident_memory_policy.cpp)
    target_include_directories(resident_memory_policy_test PRIVATE ${ZEROMOE_INCLUDE_DIRS})
    add_executable(phase_route_test EXCLUDE_FROM_ALL tests/test_phase_routes.cpp)
    target_include_directories(phase_route_test PRIVATE ${ZEROMOE_INCLUDE_DIRS})

    add_executable(mimo2_spec_test EXCLUDE_FROM_ALL tests/test_mimo2_spec.cpp)
    target_include_directories(mimo2_spec_test PRIVATE ${ZEROMOE_INCLUDE_DIRS})

    # Exact F32 parity for DeepSeek's quantized grouped output projection.
    # Uses the real CPU dot and GGML quantizer/dequantizer as the oracle.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_grouped_outproj_test EXCLUDE_FROM_ALL
            tests/test_dsv41_grouped_outproj.cpp
            backends/cpu/kernels_cpu.cpp
            backends/cpu/ggml_grids.cpp
            kernels/quant/kquant_matmul.cu)
        target_include_directories(dsv41_grouped_outproj_test PRIVATE
            ${ZEROMOE_GGML_SRC_DIR})
        target_compile_options(dsv41_grouped_outproj_test PRIVATE
            ${ZEROMOE_AVX512_FLAGS})
        set_target_properties(dsv41_grouped_outproj_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
        target_link_libraries(dsv41_grouped_outproj_test PRIVATE
            CUDA::cudart ggml)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(dsv41_grouped_outproj_test PRIVATE
                OpenMP::OpenMP_CXX)
        endif()
    endif()

    # Accuracy of the GPU Q5_K F32-activation matvec against float64 and the CPU dot.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_q5k_matvec_test EXCLUDE_FROM_ALL
            tests/test_dsv41_q5k_matvec.cpp
            backends/cpu/kernels_cpu.cpp
            backends/cpu/ggml_grids.cpp
            kernels/quant/kquant_matmul.cu)
        target_include_directories(dsv41_q5k_matvec_test PRIVATE
            ${ZEROMOE_GGML_SRC_DIR})
        target_compile_options(dsv41_q5k_matvec_test PRIVATE
            ${ZEROMOE_AVX512_FLAGS})
        set_target_properties(dsv41_q5k_matvec_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
        target_link_libraries(dsv41_q5k_matvec_test PRIVATE CUDA::cudart ggml)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(dsv41_q5k_matvec_test PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()

    # Bitwise same-input device inverse-RoPE vs the unchanged host sequence.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_device_rope_test EXCLUDE_FROM_ALL
            tests/test_dsv41_device_rope.cpp
            kernels/models/dsv41_head_attention.cu)
        target_include_directories(dsv41_device_rope_test PRIVATE models/base)
        target_compile_options(dsv41_device_rope_test PRIVATE ${ZEROMOE_AVX512_FLAGS})
        set_target_properties(dsv41_device_rope_test PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
        target_link_libraries(dsv41_device_rope_test PRIVATE CUDA::cudart)
    endif()

    # Accuracy of the GPU single-token head attention against float64.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_head_attention_test EXCLUDE_FROM_ALL
            tests/test_dsv41_head_attention.cpp
            backends/cpu/kernels_cpu.cpp
            backends/cpu/ggml_grids.cpp
            kernels/models/dsv41_head_attention.cu)
        target_include_directories(dsv41_head_attention_test PRIVATE
            ${ZEROMOE_GGML_SRC_DIR})
        target_compile_options(dsv41_head_attention_test PRIVATE
            ${ZEROMOE_AVX512_FLAGS})
        set_target_properties(dsv41_head_attention_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
        target_link_libraries(dsv41_head_attention_test PRIVATE CUDA::cudart ggml)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(dsv41_head_attention_test PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()

    # Bitwise parity of the GPU Lightning-indexer scores with the host loop.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_indexer_score_test EXCLUDE_FROM_ALL
            tests/test_dsv41_indexer_score.cpp
            kernels/models/dsv41_indexer_score.cu)
        target_compile_options(dsv41_indexer_score_test PRIVATE
            ${ZEROMOE_AVX512_FLAGS})
        set_target_properties(dsv41_indexer_score_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
        target_link_libraries(dsv41_indexer_score_test PRIVATE CUDA::cudart)
    endif()

    # DeepSeek V4.1 key formats: the GPU kernel against the host codec.
    add_executable(dsv41_kv_codec_gpu_test EXCLUDE_FROM_ALL
        tests/dsv41_kv_codec_gpu_test.cpp kernels/models/dsv41_kv_codec.cu)
    set_target_properties(dsv41_kv_codec_gpu_test PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_link_libraries(dsv41_kv_codec_gpu_test PRIVATE CUDA::cudart)

    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(dsv41_cache_graph_test EXCLUDE_FROM_ALL
            tests/test_dsv41_cache_graph.cpp kernels/quant/kquant_matmul.cu)
        target_compile_definitions(dsv41_cache_graph_test PRIVATE
            ZEROMOE_USE_GGML_CUDA=1)
        set_target_properties(dsv41_cache_graph_test PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES 86)
        target_include_directories(dsv41_cache_graph_test PRIVATE
            ${ZEROMOE_GGML_SRC_DIR})
        target_link_libraries(dsv41_cache_graph_test PRIVATE
            CUDA::cudart ggml ggml-cuda)
    endif()

    # Unit test for backends/cuda/cuda_raii.hpp (RAII device/pinned memory, events, streams).
    add_executable(cuda_raii_test EXCLUDE_FROM_ALL tests/test_cuda_raii.cpp)
    target_include_directories(cuda_raii_test PRIVATE ${ZEROMOE_INCLUDE_DIRS})
    target_link_libraries(cuda_raii_test PRIVATE CUDA::cudart)

    # GGML Qwen CPU MoE timing probe.  The same source is also compiled
    # by bench/run_qwen_cpu_moe_compare.sh against llama.cpp's GGML shared
    # libraries, giving a layer-graph comparison without loading a model.
    add_executable(qwen_cpu_moe_ggml_bench
        bench/qwen_cpu_moe_ggml_bench.cpp)
    target_include_directories(qwen_cpu_moe_ggml_bench PRIVATE
        ${ZEROMOE_GGML_SRC_DIR})
    target_compile_options(qwen_cpu_moe_ggml_bench PRIVATE
        ${ZEROMOE_AVX512_FLAGS})
    target_link_libraries(qwen_cpu_moe_ggml_bench PRIVATE ggml)

    # One-block IQ2_XXS CPU-vs-CUDA diagnostic.  This is deliberately a
    # separate opt-in executable: it reports the CPU Q8_K and CUDA Q8_1
    # activation quantization contracts plus the actual ggml_mul_mat_id
    # result, without changing the production dispatch path.
    if(ZEROMOE_USE_GGML_CUDA)
        add_executable(qwen_iq2_cpu_cuda_probe
            bench/qwen_iq2_cpu_cuda_probe.cpp
            backends/cpu/ggml_grids.cpp)
        target_include_directories(qwen_iq2_cpu_cuda_probe PRIVATE
            ${ZEROMOE_GGML_SRC_DIR}
            ${ZEROMOE_GGML_SRC_DIR}/src)
        target_compile_options(qwen_iq2_cpu_cuda_probe PRIVATE
            ${ZEROMOE_AVX512_FLAGS})
        target_link_libraries(qwen_iq2_cpu_cuda_probe PRIVATE
            ggml ggml-cuda CUDA::cudart)
        target_compile_definitions(qwen_iq2_cpu_cuda_probe PRIVATE
            ZEROMOE_USE_GGML_CUDA=1)
    endif()

    # Layer-13 pointer-indirection Phase-1 laboratory.  This target links
    # only the real IQ1_M/IQ4_NL production kernels, the device SwiGLU
    # activation, and the project's GGML lookup tables.  It intentionally
    # does not link the engine or mutate runtime dispatch; see the benchmark
    # source for the VRAM/mapped/H2D-stage conditions and M=1/3/6 contention
    # protocol.
    if(EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/bench/qwen4exp_pointer_spike.cu")
        add_executable(qwen4exp_pointer_spike
            bench/qwen4exp_pointer_spike.cu
            kernels/quant/iq1_dequant.cu
            kernels/quant/iq4xs_matmul.cu
            kernels/math/expert_activation.cu
            backends/cpu/ggml_grids.cpp)
        target_include_directories(qwen4exp_pointer_spike PRIVATE
            ${ZEROMOE_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda
            ${ZEROMOE_GGML_SRC_DIR})
        set_target_properties(qwen4exp_pointer_spike PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            CUDA_ARCHITECTURES 86)
        target_link_libraries(qwen4exp_pointer_spike PRIVATE CUDA::cudart)

        # Layer-13 Phase-2 graph/staging laboratory.  This deliberately
        # remains separate from the engine: it validates device route IDs,
        # the constant descriptor table, staged pointer gathering, and the
        # indirect production kernels before any runtime dispatch change.
        add_executable(qwen4exp_staging_spike
            bench/qwen4exp_staging_spike.cu
            kernels/quant/iq1_dequant.cu
            kernels/quant/iq4xs_matmul.cu
            kernels/math/expert_activation.cu
            backends/cpu/ggml_grids.cpp)
        target_include_directories(qwen4exp_staging_spike PRIVATE
            ${ZEROMOE_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda
            ${ZEROMOE_GGML_SRC_DIR})
        set_target_properties(qwen4exp_staging_spike PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            CUDA_ARCHITECTURES 86)
        target_link_libraries(qwen4exp_staging_spike PRIVATE CUDA::cudart)
    endif()

    # CPUOffload Milestone-C synthetic graph sandbox.  This target is
    # deliberately independent of the model engine and GGML: it validates
    # only the serialized-vs-branched D2H -> synchronous host-node -> H2D
    # topology and the dependent device combine.
    add_executable(qwen_cpu_offload_graph_sandbox
        bench/qwen_cpu_offload_graph_sandbox.cu)
    set_target_properties(qwen_cpu_offload_graph_sandbox PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES 86)
    target_link_libraries(qwen_cpu_offload_graph_sandbox PRIVATE CUDA::cudart)

    # CPUOffload ring wait-latency microbenchmark (Tier 1). Exercises the
    # REAL QwenCpuOffloadRing class (models/qwen/qwen_cpu_offload_ring.cpp) with a
    # synthetic CPU worker thread standing in for GgmlQwenCpuMoeRunner, to
    # isolate ZEROMOE_QWEN4EXP_RING_SPIN_US's effect on wait latency from
    # decode-loop noise. No GGML/model dependency.
    add_executable(qwen_cpu_offload_ring_spin_bench
        bench/qwen_cpu_offload_ring_spin_bench.cpp
        models/qwen/qwen_cpu_offload_ring.cpp)
    set_target_properties(qwen_cpu_offload_ring_spin_bench PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES 86)
    target_link_libraries(qwen_cpu_offload_ring_spin_bench PRIVATE
        CUDA::cudart)

    # Tools are built by the subdirectory CMakeLists as well, but ensure the
    # root can also drive them.
    add_subdirectory(tools)

# ---------------------------------------------------------------------------
# CPU-only build (macOS, or Linux without CUDA)
# ---------------------------------------------------------------------------
else()
    message(STATUS "ZeroMoE: CPU-only build path selected")

    # Choose the right CPU kernel backend.
    set(ZEROMOE_CPU_KERNEL_SRCS)
    # models/base/safetensors_adapter.cpp was never registered here even though
    # tests/test_components.cpp's test_safetensors_adapter() calls it
    # directly -- test_components (and any other target linking
    # kernels_cpu) failed to link with undefined SafetensorsAdapter symbols
    # regardless of platform, unrelated to Apple Silicon vs x86 below.
    list(APPEND ZEROMOE_CPU_KERNEL_SRCS
        models/base/safetensors_adapter.cpp)
    if(ZEROMOE_APPLE_SILICON)
        list(APPEND ZEROMOE_CPU_KERNEL_SRCS backends/cpu/kernels_cpu_neon.cpp)
        message(STATUS "ZeroMoE: using ARM NEON CPU kernel backend")
        if(ZEROMOE_METAL)
            list(APPEND ZEROMOE_CPU_KERNEL_SRCS backends/cpu/kernels_metal.mm)
            message(STATUS
                "ZeroMoE: Metal/MPS dispatch enabled for prefill-sized F32 matmul "
                "(S>=32; falls back to NEON)")
        endif()
    else()
        list(APPEND ZEROMOE_CPU_KERNEL_SRCS backends/cpu/kernels_cpu.cpp)
        message(STATUS "ZeroMoE: using x86 AVX-512 CPU kernel backend")
    endif()

    add_library(kernels_cpu STATIC ${ZEROMOE_CPU_KERNEL_SRCS})
    zeromoe_enable_inkling_tokenizer(kernels_cpu PUBLIC)
    target_compile_options(kernels_cpu PRIVATE ${ZEROMOE_AVX512_FLAGS})
    target_include_directories(kernels_cpu PUBLIC
        ${ZEROMOE_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/models
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(kernels_cpu PUBLIC OpenMP::OpenMP_CXX)
    endif()

    # Apple Silicon tuning: prefer the Apple-specific CPU tuning when the
    # toolchain supports it.  This benefits M3/M4/M5 (and is harmless on M1/M2).
    if(ZEROMOE_APPLE_SILICON)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-mcpu=apple-m3" ZEROMOE_HAS_APPLE_M3_FLAG)
        if(ZEROMOE_HAS_APPLE_M3_FLAG)
            target_compile_options(kernels_cpu PRIVATE -mcpu=apple-m3)
            message(STATUS "ZeroMoE: applied -mcpu=apple-m3 to CPU kernels")
        endif()
        if(ZEROMOE_METAL)
            set_source_files_properties(backends/cpu/kernels_metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
            find_library(METAL_FRAMEWORK Metal REQUIRED)
            find_library(MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)
            # Foundation (and through it libobjc) must be PUBLIC: kernels_metal.mm
            # is compiled with ARC, so every consumer of this static library --
            # not just test_components and zeromoe_cpu -- needs the Objective-C
            # runtime at link time, or it fails with _objc_msgSend undefined.
            find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
            target_link_libraries(kernels_cpu PUBLIC ${METAL_FRAMEWORK} ${MPS_FRAMEWORK}
                                                     ${FOUNDATION_FRAMEWORK})
            target_compile_definitions(kernels_cpu PUBLIC ZEROMOE_METAL=1)
        endif()
    endif()

    target_sources(kernels_cpu PRIVATE
        backends/cpu/ggml_dequant.cpp
        backends/cpu/ggml_grids.cpp
        core/cpu_stage_profile.cpp)
    target_link_libraries(kernels_cpu PUBLIC ggml)
    target_include_directories(kernels_cpu PUBLIC ${ZEROMOE_GGML_SRC_DIR})

    # CPU-only component tests (cross-platform, no CUDA)
    add_executable(test_components tests/test_components.cpp)
    target_link_libraries(test_components PRIVATE kernels_cpu)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_components PRIVATE OpenMP::OpenMP_CXX)
    endif()

    # CPU-only inference binary (zeromoe_cpu)
    add_library(zeromoe_cpu_runtime STATIC
        backends/cpu/cpu_dense.cpp
        backends/cpu/cpu_engine.cpp
        backends/cpu/cpu_forward.cpp
        backends/cpu/cpu_model_backend.cpp
        models/qwen/cpu_qwen_moe.cpp
        models/qwen/cpu_qwen4exp.cpp
    )
    target_include_directories(zeromoe_cpu_runtime PUBLIC
        ${ZEROMOE_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/models
    )
    target_link_libraries(zeromoe_cpu_runtime PUBLIC kernels_cpu)
    add_executable(zeromoe_cpu backends/cpu/cpu_main.cpp)
    target_compile_definitions(zeromoe_cpu PRIVATE
        ZEROMOE_BUILD_TYPE="$<CONFIG>"
        ${ZEROMOE_VERSION_DEFINITIONS})

    # When the kernel backend contains Objective-C++ (Metal dispatch), the
    # final executable must link the Objective-C runtime / Foundation so the
    # linker resolves ARC/runtime symbols from the static library objects.
    if(ZEROMOE_METAL AND ZEROMOE_APPLE_SILICON)
        find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
        foreach(_tgt test_components zeromoe_cpu)
            target_link_libraries(${_tgt} PRIVATE ${FOUNDATION_FRAMEWORK})
        endforeach()
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(zeromoe_cpu_runtime PUBLIC OpenMP::OpenMP_CXX)
    endif()

    # ------------------------------------------------------------------
    # Native MLX backend (Apple silicon, safetensors)
    # ------------------------------------------------------------------
    if(ZEROMOE_MLX)
        add_library(zeromoe_mlx_runtime STATIC
            backends/mlx/mlx_tokenizer.cpp
            backends/mlx/mlx_config.cpp
            backends/mlx/mlx_weights.cpp
            backends/mlx/mlx_inkling2.cpp
            backends/mlx/mlx_gguf.cpp
            backends/mlx/mlx_iq.cpp
            backends/mlx/mlx_delta_net.cpp
            backends/mlx/mlx_qwen4.cpp
            backends/mlx/mlx_qwen4_ops.cpp
            backends/mlx/mlx_dspark.cpp
            backends/mlx/mlx_minicpm5.cpp
            backends/mlx/mlx_model.cpp
            backends/mlx/ane_bridge.mm
            models/base/safetensors_adapter.cpp)
        target_include_directories(zeromoe_mlx_runtime PUBLIC
            ${ZEROMOE_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/models
            ${CMAKE_CURRENT_SOURCE_DIR}/models/base
            ${CMAKE_CURRENT_SOURCE_DIR}/core
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/mlx
            ${ZEROMOE_MLX_INCLUDE_DIR})
        target_link_libraries(zeromoe_mlx_runtime PUBLIC ${ZEROMOE_MLX_LIBRARY})
        find_library(COREML_FRAMEWORK CoreML REQUIRED)
        find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
        target_link_libraries(zeromoe_mlx_runtime PUBLIC
            ${COREML_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
        zeromoe_enable_inkling_tokenizer(zeromoe_mlx_runtime PUBLIC)
        if(TARGET PkgConfig::PCRE2)
            target_compile_definitions(zeromoe_mlx_runtime PUBLIC ZEROMOE_USE_PCRE2=1)
        endif()
        set_source_files_properties(backends/mlx/ane_bridge.mm
            PROPERTIES COMPILE_FLAGS "-fobjc-arc")

        add_executable(zeromoe_mlx backends/mlx/mlx_main.cpp)
        target_link_libraries(zeromoe_mlx PRIVATE zeromoe_mlx_runtime)
        target_compile_definitions(zeromoe_mlx PRIVATE
            ZEROMOE_BUILD_TYPE="$<CONFIG>"
            ${ZEROMOE_VERSION_DEFINITIONS})
        set_target_properties(zeromoe_mlx PROPERTIES
            BUILD_RPATH "${_ZEROMOE_MLX_RUNTIME_DIR}"
            BUILD_WITH_INSTALL_RPATH OFF)

        if(TARGET PkgConfig::PCRE2)
            add_executable(mlx_tokenizer_test tests/test_mlx_tokenizer.cpp)
            target_link_libraries(mlx_tokenizer_test PRIVATE zeromoe_mlx_runtime)
            add_test(NAME mlx_tokenizer COMMAND mlx_tokenizer_test)
            add_executable(mlx_gguf_test tests/test_mlx_gguf.cpp)
            target_link_libraries(mlx_gguf_test PRIVATE zeromoe_mlx_runtime)
            add_test(NAME mlx_gguf COMMAND mlx_gguf_test)
            add_executable(mlx_sampler_test tests/test_mlx_sampler.cpp)
            target_link_libraries(mlx_sampler_test PRIVATE zeromoe_mlx_runtime)
            add_test(NAME mlx_sampler COMMAND mlx_sampler_test)
            add_executable(mlx_minicpm5_tokenizer_test tests/test_mlx_minicpm5_tokenizer.cpp)
            target_link_libraries(mlx_minicpm5_tokenizer_test PRIVATE zeromoe_mlx_runtime)
            add_test(NAME mlx_minicpm5_tokenizer COMMAND mlx_minicpm5_tokenizer_test)
        endif()
        add_executable(mlx_delta_net_test tests/test_mlx_delta_net.cpp)
        target_link_libraries(mlx_delta_net_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_delta_net COMMAND mlx_delta_net_test)
        add_executable(mlx_qwen4_ops_test tests/test_mlx_qwen4_ops.cpp)
        target_link_libraries(mlx_qwen4_ops_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_qwen4_ops COMMAND mlx_qwen4_ops_test)
        add_executable(mlx_iq_test tests/test_mlx_iq.cpp)
        target_link_libraries(mlx_iq_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_iq COMMAND mlx_iq_test)
        add_executable(mlx_slot_cache_test tests/test_mlx_slot_cache.cpp)
        target_include_directories(mlx_slot_cache_test PRIVATE backends/mlx)
        add_test(NAME mlx_slot_cache COMMAND mlx_slot_cache_test)
        add_executable(mlx_safetensors_test tests/test_mlx_safetensors.cpp)
        target_link_libraries(mlx_safetensors_test PRIVATE zeromoe_mlx_runtime)
        add_test(NAME mlx_safetensors COMMAND mlx_safetensors_test)
    endif()

    # Tools
    add_subdirectory(tools)
endif()

message(STATUS "ZeroMoE: configure done")

enable_testing()
add_subdirectory(server)
if(TARGET zeromoe)
    target_link_libraries(zeromoe PRIVATE zeromoe_server)
else()
    add_library(zeromoe_cpu_api STATIC backends/cpu/cpu_api.cpp)
    target_link_libraries(zeromoe_cpu_api PUBLIC zeromoe_cpu_runtime zeromoe_server)
    target_link_libraries(zeromoe_cpu PRIVATE zeromoe_cpu_api)
        add_executable(cpu_api_tests tests/cpu_api_test.cpp)
        target_link_libraries(cpu_api_tests PRIVATE zeromoe_cpu_api)
        add_test(NAME cpu_api_tests COMMAND cpu_api_tests)
endif()

if(TARGET zeromoe)
    set(_zeromoe_provenance_args
        stamp
        --binary "$<TARGET_FILE:zeromoe>"
        --repo "${CMAKE_CURRENT_SOURCE_DIR}"
        --build-dir "${CMAKE_BINARY_DIR}"
        --expected-commit "${ZEROMOE_CONFIGURED_SOURCE_COMMIT}"
        --expected-source-snapshot-sha256 "${ZEROMOE_CONFIGURED_SOURCE_SNAPSHOT_SHA256}")
    if(ZEROMOE_GGML_ROOT)
        list(APPEND _zeromoe_provenance_args --ggml-root "${ZEROMOE_GGML_ROOT}")
    endif()
    # Only claim a revision for the tree ZeroMoE itself placed in the build
    # directory. A user-supplied ZEROMOE_GGML_ROOT may be any revision, so let
    # the tool read its ggml-src.txt instead of stamping one it never built.
    if(_zeromoe_ggml_provenance_base)
        list(APPEND _zeromoe_provenance_args --ggml-base "${_zeromoe_ggml_provenance_base}")
    endif()
    add_custom_command(TARGET zeromoe POST_BUILD
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_provenance.py"
                ${_zeromoe_provenance_args}
        COMMENT "Stamping source and GGML provenance for zeromoe"
        VERBATIM COMMAND_EXPAND_LISTS)
    set_property(TARGET zeromoe APPEND PROPERTY LINK_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_provenance.py")
endif()

# Windows POSIX layer (compat/win32): applied to ZeroMoE's own targets only, never to ggml or third-party code.
if(WIN32)
    add_library(zeromoe_win32 STATIC compat/win32/zm_win32.cpp)
    set(_zm_win32_dir "${CMAKE_CURRENT_SOURCE_DIR}/compat/win32")
    target_include_directories(zeromoe_win32 PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${_zm_win32_dir}>")
    target_compile_definitions(zeromoe_win32 PUBLIC NOMINMAX NOGDI WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES
        _CRT_SECURE_NO_WARNINGS)
    target_compile_options(zeromoe_win32 INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/FI${_zm_win32_dir}/zm_win32.h>")
    target_link_libraries(zeromoe_win32 PUBLIC psapi)
    if(TARGET zeromoe)
        # nvcuda.dll comes with the display driver. Load it on first use, so --version and --help work without one.
        target_link_options(zeromoe PRIVATE /DELAYLOAD:nvcuda.dll)
        target_link_libraries(zeromoe PRIVATE delayimp)
    endif()
    foreach(_dir "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tools")
        get_property(_targets DIRECTORY "${_dir}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_target IN LISTS _targets)
            get_target_property(_type ${_target} TYPE)
            if(NOT _target STREQUAL "zeromoe_win32" AND _type MATCHES "^(EXECUTABLE|STATIC_LIBRARY)$")
                target_link_libraries(${_target} PRIVATE zeromoe_win32)
            endif()
        endforeach()
    endforeach()
endif()
