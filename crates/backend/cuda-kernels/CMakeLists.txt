cmake_minimum_required(VERSION 3.20)
project(infer_cuda_kernels LANGUAGES NONE)

set(INFER_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(INFER_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
set(INFER_KERNEL_API_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-api/include")
set(INFER_FLASHINFER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer/include")
set(INFER_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass")
set(INFER_NVCC_COMPILE_SCRIPT "${INFER_REPO_ROOT}/tools/cuda/nvcc_compile.py")

set(INFER_NVCC "" CACHE FILEPATH "Path to the NVIDIA nvcc compiler driver")
set(INFER_CUDA_INCLUDE_DIR "" CACHE PATH "Optional CUDA Toolkit include directory containing cuda.h")
set(INFER_PYTHON "" CACHE FILEPATH "Path to the Python 3 interpreter")
set(INFER_FATBIN_OUT_DIR "${CMAKE_BINARY_DIR}/fatbins" CACHE PATH "Output directory for .fatbin artifacts")
set(INFER_CUDA_ARCH_MODE "release" CACHE STRING "Build preset mode: release (multi-arch) or dev (single native SM)")
set(INFER_CUDA_ARCH "" CACHE STRING "Explicit target SM for dev mode (e.g. sm_120a or 120)")
set(INFER_NVCC_THREADS "1" CACHE STRING "Threads passed via --threads to each nvcc invocation")
set(INFER_ALLOW_SPILL_BYTES "0" CACHE STRING "Maximum allowed ptxas register spill bytes per kernel")
set(INFER_CUDA_HOST_COMPILER "" CACHE FILEPATH "Optional host C++ compiler passed to nvcc via -ccbin")
set(INFER_NVCC_LAUNCHER "" CACHE FILEPATH "Optional compiler cache launcher (sccache or ccache)")

if(NOT INFER_NVCC)
    set(_infer_nvcc_hints /opt/cuda/bin /usr/local/cuda/bin /usr/lib/cuda/bin)
    if(DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
        list(APPEND _infer_nvcc_hints "$ENV{CONDA_PREFIX}/bin")
    endif()
    find_program(_infer_nvcc_found NAMES nvcc HINTS ${_infer_nvcc_hints} REQUIRED)
    set(INFER_NVCC "${_infer_nvcc_found}")
endif()
if(NOT INFER_PYTHON)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(INFER_PYTHON "${Python3_EXECUTABLE}")
endif()

if(NOT INFER_CUDA_INCLUDE_DIR)
    get_filename_component(_infer_nvcc_bin_dir "${INFER_NVCC}" DIRECTORY)
    get_filename_component(_infer_nvcc_root "${_infer_nvcc_bin_dir}" DIRECTORY)
    set(_infer_cuda_roots "")
    foreach(_env_var CUDA_TOOLKIT_PATH CUDA_HOME CUDA_PATH CONDA_PREFIX)
        if(DEFINED ENV{${_env_var}} AND NOT "$ENV{${_env_var}}" STREQUAL "")
            list(APPEND _infer_cuda_roots "$ENV{${_env_var}}")
        endif()
    endforeach()
    list(APPEND _infer_cuda_roots "${_infer_nvcc_root}")
    set(_infer_cuda_subdirs "include" "targets/x86_64-linux/include" "targets/sbsa-linux/include" "targets/aarch64-linux/include")
    if(DEFINED ENV{CUDA_TOOLKIT_TARGET_DIR} AND NOT "$ENV{CUDA_TOOLKIT_TARGET_DIR}" STREQUAL "")
        list(PREPEND _infer_cuda_subdirs "targets/$ENV{CUDA_TOOLKIT_TARGET_DIR}/include")
    endif()
    foreach(_root IN LISTS _infer_cuda_roots)
        foreach(_sub IN LISTS _infer_cuda_subdirs)
            if(EXISTS "${_root}/${_sub}/cuda.h")
                set(INFER_CUDA_INCLUDE_DIR "${_root}/${_sub}")
                break()
            endif()
        endforeach()
        if(INFER_CUDA_INCLUDE_DIR)
            break()
        endif()
    endforeach()
endif()
set(_infer_cuda_inc_flags "")
if(INFER_CUDA_INCLUDE_DIR)
    set(_infer_cuda_inc_flags -isystem "${INFER_CUDA_INCLUDE_DIR}")
    message(STATUS "infer-cuda-kernels cuda-include=${INFER_CUDA_INCLUDE_DIR}")
endif()
set(_infer_launcher_explicit FALSE)
if(INFER_NVCC_LAUNCHER)
    set(_infer_launcher_explicit TRUE)
endif()

execute_process(
    COMMAND "${INFER_NVCC}" --list-gpu-code
    OUTPUT_VARIABLE _infer_gpu_codes_raw
    ERROR_VARIABLE _infer_gpu_codes_err
    RESULT_VARIABLE _infer_gpu_codes_rc
)
if(NOT _infer_gpu_codes_rc EQUAL 0)
    message(FATAL_ERROR "${INFER_NVCC} --list-gpu-code failed: ${_infer_gpu_codes_err}")
endif()

set(_infer_supported_sms "")
string(REPLACE "\n" ";" _infer_gpu_code_lines "${_infer_gpu_codes_raw}")
foreach(_line IN LISTS _infer_gpu_code_lines)
    string(STRIP "${_line}" _trimmed)
    if(_trimmed MATCHES "^sm_([0-9]+)$")
        list(APPEND _infer_supported_sms "${CMAKE_MATCH_1}")
    endif()
endforeach()
list(REMOVE_DUPLICATES _infer_supported_sms)

if(NOT "90" IN_LIST _infer_supported_sms)
    message(FATAL_ERROR "${INFER_NVCC} does not report sm_90 in --list-gpu-code; CUDA Toolkit 12.4+ is required")
endif()

function(_infer_try_nvcc_compile _out_ok _out_err)
    set(_probe_cu "${CMAKE_BINARY_DIR}/_infer_probe.cu")
    set(_probe_out "${CMAKE_BINARY_DIR}/_infer_probe.fatbin")
    file(WRITE "${_probe_cu}" "__global__ void _infer_probe() {}\n")
    execute_process(
        COMMAND ${ARGN} "${_probe_cu}" "-o" "${_probe_out}"
        OUTPUT_VARIABLE _stdout
        ERROR_VARIABLE _stderr
        RESULT_VARIABLE _rc
    )
    file(REMOVE "${_probe_cu}" "${_probe_out}")
    if(_rc EQUAL 0)
        set(${_out_ok} TRUE PARENT_SCOPE)
        set(${_out_err} "" PARENT_SCOPE)
    else()
        set(${_out_ok} FALSE PARENT_SCOPE)
        set(${_out_err} "${_stdout}${_stderr}" PARENT_SCOPE)
    endif()
endfunction()

function(_infer_resolve_host_compiler _out_ccbin_flags)
    set(_explicit_cc "${INFER_CUDA_HOST_COMPILER}")
    if(NOT _explicit_cc AND DEFINED ENV{CUDAHOSTCXX} AND NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
        set(_explicit_cc "$ENV{CUDAHOSTCXX}")
    endif()
    if(_explicit_cc)
        _infer_try_nvcc_compile(_ok _err
            "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90" "-ccbin" "${_explicit_cc}" ${_infer_cuda_inc_flags}
        )
        if(NOT _ok)
            message(FATAL_ERROR
                "Host C++ compiler `${_explicit_cc}` failed nvcc sanity compile:\n${_err}\n"
                "Set CUDAHOSTCXX / INFER_CUDA_HOST_COMPILER to a compiler supported by ${INFER_NVCC}."
            )
        endif()
        message(STATUS "infer-cuda-kernels host-compiler=${_explicit_cc} (explicit)")
        set(${_out_ccbin_flags} "-ccbin" "${_explicit_cc}" PARENT_SCOPE)
        return()
    endif()

    _infer_try_nvcc_compile(_default_ok _default_err
        "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90" ${_infer_cuda_inc_flags}
    )
    if(_default_ok)
        set(${_out_ccbin_flags} "" PARENT_SCOPE)
        return()
    endif()

    set(_candidates g++-13 g++-12 g++-11 clang++-18 clang++-17 clang++-16 clang++ g++)
    foreach(_cand IN LISTS _candidates)
        unset(_cand_path CACHE)
        find_program(_cand_path NAMES "${_cand}")
        if(_cand_path)
            _infer_try_nvcc_compile(_cand_ok _cand_err
                "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90" "-ccbin" "${_cand_path}" ${_infer_cuda_inc_flags}
            )
            if(_cand_ok)
                message(STATUS "infer-cuda-kernels host-compiler=${_cand_path} (auto-selected fallback)")
                set(${_out_ccbin_flags} "-ccbin" "${_cand_path}" PARENT_SCOPE)
                return()
            endif()
        endif()
    endforeach()

    message(FATAL_ERROR
        "No compatible host C++ compiler found for ${INFER_NVCC}.\n"
        "Default nvcc probe failed with:\n${_default_err}\n"
        "Install a supported host compiler (e.g. g++-12 or g++-13) or set CUDAHOSTCXX."
    )
endfunction()

_infer_resolve_host_compiler(_infer_ccbin_flags)

if(NOT _infer_launcher_explicit)
    foreach(_launcher_name sccache ccache)
        unset(_infer_launcher_cand CACHE)
        find_program(_infer_launcher_cand NAMES "${_launcher_name}")
        if(_infer_launcher_cand)
            _infer_try_nvcc_compile(_launcher_ok _launcher_err
                "${_infer_launcher_cand}" "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90" ${_infer_ccbin_flags} ${_infer_cuda_inc_flags}
            )
            if(_launcher_ok)
                set(INFER_NVCC_LAUNCHER "${_infer_launcher_cand}")
                break()
            else()
                message(STATUS "Skipping incompatible NVCC launcher ${_infer_launcher_cand}")
            endif()
        endif()
    endforeach()
endif()

function(_infer_probe_arch_suffix _sm _out_var)
    _infer_try_nvcc_compile(_probe_ok _probe_err
        "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_${_sm}a,code=sm_${_sm}a" ${_infer_ccbin_flags} ${_infer_cuda_inc_flags}
    )
    set(${_out_var} "${_probe_ok}" PARENT_SCOPE)
endfunction()

_infer_probe_arch_suffix(90 _infer_has_90a)
_infer_probe_arch_suffix(100 _infer_has_100a)
_infer_probe_arch_suffix(120 _infer_has_120a)
_infer_probe_arch_suffix(121 _infer_has_121a)

function(_infer_probe_nvcc_flag _flag _out_var)
    _infer_try_nvcc_compile(_probe_ok _probe_err
        "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90" ${_infer_ccbin_flags} ${_infer_cuda_inc_flags} "${_flag}"
    )
    set(${_out_var} "${_probe_ok}" PARENT_SCOPE)
endfunction()

_infer_probe_nvcc_flag("--compress-mode=size" _infer_has_compress_mode)

function(_infer_format_sm_code _sm _out_arch_suffix)
    if(_sm STREQUAL "90" AND _infer_has_90a)
        set(${_out_arch_suffix} "90a" PARENT_SCOPE)
    elseif(_sm STREQUAL "100" AND _infer_has_100a)
        set(${_out_arch_suffix} "100a" PARENT_SCOPE)
    elseif(_sm STREQUAL "120" AND _infer_has_120a)
        set(${_out_arch_suffix} "120a" PARENT_SCOPE)
    elseif(_sm STREQUAL "121" AND _infer_has_121a)
        set(${_out_arch_suffix} "121a" PARENT_SCOPE)
    else()
        set(${_out_arch_suffix} "${_sm}" PARENT_SCOPE)
    endif()
endfunction()

set(_infer_target_sms 75 80 86 89 90 100 103 120 121)
if(INFER_CUDA_ARCH_MODE STREQUAL "dev")
    set(_dev_sm "${INFER_CUDA_ARCH}")
    if(NOT _dev_sm)
        find_program(_infer_nvidia_smi NAMES nvidia-smi)
        if(_infer_nvidia_smi)
            execute_process(
                COMMAND "${_infer_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _smi_caps
                ERROR_QUIET
                RESULT_VARIABLE _smi_rc
            )
            if(_smi_rc EQUAL 0)
                string(REPLACE "\n" ";" _smi_lines "${_smi_caps}")
                list(GET _smi_lines 0 _first_cap)
                string(STRIP "${_first_cap}" _first_cap)
                string(REPLACE "." "" _dev_sm "${_first_cap}")
            endif()
        endif()
    endif()
    string(STRIP "${_dev_sm}" _dev_sm)
    string(REPLACE "." "" _dev_sm "${_dev_sm}")
    string(REGEX REPLACE "^sm_" "" _dev_sm "${_dev_sm}")
    string(REGEX REPLACE "a$" "" _dev_sm_num "${_dev_sm}")
    if(NOT _dev_sm_num)
        message(FATAL_ERROR "INFER_CUDA_ARCH_MODE=dev requires INFER_CUDA_ARCH or a visible GPU via nvidia-smi")
    endif()
    if(NOT "${_dev_sm_num}" IN_LIST _infer_supported_sms)
        message(FATAL_ERROR "Detected/requested dev SM `${_dev_sm_num}` is not supported by ${INFER_NVCC}")
    endif()
    set(_infer_target_sms "${_dev_sm_num}")
    message(STATUS "infer-cuda-kernels preset=dev target=sm_${_dev_sm_num}")
else()
    message(STATUS "infer-cuda-kernels preset=release archs=${_infer_target_sms} (90a=${_infer_has_90a}, 100a=${_infer_has_100a}, 120a=${_infer_has_120a})")
endif()

set(_infer_common_nvcc_flags
    -std=c++17
    -O3
    --fatbin
    --extra-device-vectorization
    --expt-relaxed-constexpr
    --display-error-number
    -Werror=all-warnings
    "--threads=${INFER_NVCC_THREADS}"
)
if(_infer_ccbin_flags)
    list(APPEND _infer_common_nvcc_flags ${_infer_ccbin_flags})
endif()
if(_infer_cuda_inc_flags)
    list(APPEND _infer_common_nvcc_flags ${_infer_cuda_inc_flags})
endif()
if(_infer_has_compress_mode)
    list(APPEND _infer_common_nvcc_flags "--compress-mode=size")
endif()

set(_infer_host_strict_flag "-Xcompiler=-Wall,-Wextra,-Wshadow,-Wconversion,-Werror")
set(_infer_strict_fp_flags --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
set(_infer_compile_db_entries "")
set(_infer_all_outputs "")

function(_infer_build_gencode _min_sm _want_sm90_ptx _out_flags)
    set(_selected_sms "")
    if(INFER_CUDA_ARCH_MODE STREQUAL "dev")
        list(GET _infer_target_sms 0 _dev_num)
        if(_dev_num GREATER_EQUAL _min_sm)
            set(_selected_sms "${_dev_num}")
        else()
            set(_selected_sms "${_min_sm}")
        endif()
    else()
        foreach(_sm IN LISTS _infer_target_sms)
            if(_sm GREATER_EQUAL _min_sm AND "${_sm}" IN_LIST _infer_supported_sms)
                list(APPEND _selected_sms "${_sm}")
            endif()
        endforeach()
    endif()

    if(NOT _selected_sms)
        message(FATAL_ERROR "nvcc supports no target SM >= ${_min_sm}")
    endif()
    list(GET _selected_sms 0 _lowest_sm)

    set(_flags "")
    foreach(_sm IN LISTS _selected_sms)
        _infer_format_sm_code("${_sm}" _sm_code)
        list(APPEND _flags "-gencode" "arch=compute_${_sm_code},code=sm_${_sm_code}")
        if(_sm STREQUAL "${_lowest_sm}" OR (_want_sm90_ptx AND _sm STREQUAL "90"))
            # Forward-compatible base PTX so future unlisted GPUs can JIT safely alongside sm_*a cubins.
            list(APPEND _flags "-gencode" "arch=compute_${_sm},code=compute_${_sm}")
        endif()
    endforeach()
    set(${_out_flags} "${_flags}" PARENT_SCOPE)
endfunction()

function(infer_add_fatbin)
    cmake_parse_arguments(ARG
        "SM90_PTX;ONLY_SM90A;INCLUDE_KERNEL_API;FLASHINFER;CUTLASS"
        "NAME;SOURCE;MIN_SM;FP_MODE"
        ""
        ${ARGN}
    )
    if(NOT ARG_NAME OR NOT ARG_SOURCE OR NOT ARG_MIN_SM OR NOT ARG_FP_MODE)
        message(FATAL_ERROR "infer_add_fatbin requires NAME, SOURCE, MIN_SM, and FP_MODE")
    endif()

    set(_source_path "${INFER_KERNELS_DIR}/${ARG_SOURCE}")
    set(_output_path "${INFER_FATBIN_OUT_DIR}/${ARG_NAME}.fatbin")
    set(_depfile_path "${CMAKE_BINARY_DIR}/deps/${ARG_NAME}.d")
    set(_report_path "${CMAKE_BINARY_DIR}/ptxas-report/${ARG_NAME}.json")

    if(ARG_ONLY_SM90A)
        # Specialized Hopper-only artifact: never bundled into portable multi-arch fatbins.
        if(_infer_has_90a)
            set(_gencode_flags "-gencode" "arch=compute_90a,code=sm_90a")
        else()
            set(_gencode_flags "-gencode" "arch=compute_90,code=sm_90")
        endif()
    else()
        _infer_build_gencode("${ARG_MIN_SM}" "${ARG_SM90_PTX}" _gencode_flags)
    endif()

    set(_flags ${_infer_common_nvcc_flags})
    set(_target_spill_limit "${INFER_ALLOW_SPILL_BYTES}")
    if(ARG_FP_MODE STREQUAL "STRICT")
        list(APPEND _flags ${_infer_strict_fp_flags} "-Xptxas=-v,--warn-on-spills" "${_infer_host_strict_flag}")
    elseif(ARG_FP_MODE STREQUAL "FAST_MATH")
        # Third-party vendored FlashInfer (`d64` on `sm_100a`) allocates a single 8B local reload slot.
        set(_target_spill_limit "8")
        list(APPEND _flags --use_fast_math "-Xptxas=-v")
    elseif(ARG_FP_MODE STREQUAL "PROD")
        list(APPEND _flags "-Xptxas=-v,--warn-on-spills" "${_infer_host_strict_flag}")
    else()
        message(FATAL_ERROR "Unknown FP_MODE `${ARG_FP_MODE}` for ${ARG_NAME}")
    endif()

    # Vendored third-party headers are system includes: their warnings are upstream's.
    if(ARG_FLASHINFER)
        list(APPEND _flags
            -isystem "${INFER_FLASHINFER_INCLUDE_DIR}"
            -isystem "${INFER_KERNELS_DIR}/flashinfer-prefill"
        )
    endif()
    if(ARG_CUTLASS)
        list(APPEND _flags
            --expt-relaxed-constexpr
            -isystem "${INFER_CUTLASS_DIR}/include"
            -isystem "${INFER_CUTLASS_DIR}/examples/41_fused_multi_head_attention"
        )
    endif()
    if(ARG_INCLUDE_KERNEL_API)
        list(APPEND _flags -I "${INFER_KERNEL_API_INCLUDE_DIR}")
    endif()
    list(APPEND _flags -I "${INFER_KERNELS_DIR}")
    list(APPEND _flags ${_gencode_flags})

    add_custom_command(
        OUTPUT "${_output_path}"
        COMMAND "${INFER_PYTHON}" "${INFER_NVCC_COMPILE_SCRIPT}"
            --nvcc "${INFER_NVCC}"
            --target "${ARG_NAME}"
            --source "${_source_path}"
            --output "${_output_path}"
            --depfile "${_depfile_path}"
            --report "${_report_path}"
            --launcher "${INFER_NVCC_LAUNCHER}"
            --allow-spill-bytes "${_target_spill_limit}"
            --
            ${_flags}
        DEPENDS "${_source_path}" "${INFER_NVCC_COMPILE_SCRIPT}"
        DEPFILE "${_depfile_path}"
        COMMENT "Building CUDA fatbin ${ARG_NAME}.fatbin"
        VERBATIM
    )

    set(_updated_outputs "${_infer_all_outputs}")
    list(APPEND _updated_outputs "${_output_path}")
    set(_infer_all_outputs "${_updated_outputs}" PARENT_SCOPE)

    set(_arg_json_list "\"${INFER_NVCC}\"")
    foreach(_f IN LISTS _flags)
        string(REPLACE "\\" "\\\\" _esc "${_f}")
        string(REPLACE "\"" "\\\"" _esc "${_esc}")
        set(_arg_json_list "${_arg_json_list}, \"${_esc}\"")
    endforeach()
    set(_arg_json_list "${_arg_json_list}, \"${_source_path}\", \"-o\", \"${_output_path}\"")
    set(_entry "  {\n    \"directory\": \"${CMAKE_CURRENT_SOURCE_DIR}\",\n    \"file\": \"${_source_path}\",\n    \"arguments\": [${_arg_json_list}]\n  }")
    set(_updated_entries "${_infer_compile_db_entries}")
    list(APPEND _updated_entries "${_entry}")
    set(_infer_compile_db_entries "${_updated_entries}" PARENT_SCOPE)
endfunction()

infer_add_fatbin(NAME grouped-int-dot SOURCE "grouped-int-dot/grouped_int_dot.cu" MIN_SM 75 FP_MODE PROD)
infer_add_fatbin(NAME block-residual-ops SOURCE "block-residual-ops/block_residual_ops.cu" MIN_SM 75 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME expert-ops SOURCE "expert-ops/expert_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME hyper-ops SOURCE "hyper-ops/hyper_ops.cu" MIN_SM 75 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME dense-gemv SOURCE "dense-gemv/dense_gemv.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME core-norm-rope SOURCE "core-ops/core_norm_rope.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME core-elementwise SOURCE "core-ops/core_elementwise.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME core-sampling SOURCE "core-ops/core_sampling.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME vision-ops SOURCE "vision-ops/vision_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME draft-ops SOURCE "draft-ops/draft_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME attention-kv SOURCE "attention-ops/attention_kv.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME attention-split SOURCE "attention-ops/attention_split.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME attention-stacked SOURCE "attention-ops/attention_stacked.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME recurrent-conv SOURCE "recurrent-ops/recurrent_conv.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME recurrent-delta SOURCE "recurrent-ops/recurrent_delta.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME recurrent-chunk SOURCE "recurrent-ops/recurrent_chunk.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME projection-dense SOURCE "projection-ops/projection_dense.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME projection-fp8 SOURCE "projection-ops/projection_fp8.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME projection-fp4 SOURCE "projection-ops/projection_fp4.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME encoder-ops SOURCE "encoder-ops/encoder_ops.cu" MIN_SM 80 FP_MODE PROD)

infer_add_fatbin(NAME image-preprocess SOURCE "image-preprocess/preprocess_batch.cu" MIN_SM 75 FP_MODE STRICT)
infer_add_fatbin(NAME simt-attention SOURCE "simt-attention/simt_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME shared-attention SOURCE "shared-attention/shared_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME vector-attention SOURCE "vector-attention/vector_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME vector-attention-combined SOURCE "vector-attention-combined/v-combined.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)

infer_add_fatbin(NAME flashinfer-prefill SOURCE "flashinfer-prefill/flashinfer_prefill.cu" MIN_SM 80 FP_MODE FAST_MATH SM90_PTX FLASHINFER INCLUDE_KERNEL_API)
infer_add_fatbin(NAME flashinfer-qsa SOURCE "flashinfer-qsa/flashinfer_qsa.cu" MIN_SM 80 FP_MODE FAST_MATH SM90_PTX FLASHINFER)

infer_add_fatbin(NAME cutlass-fmha SOURCE "cutlass-fmha/cutlass_fmha.cu" MIN_SM 80 FP_MODE PROD CUTLASS)

infer_add_fatbin(NAME flashinfer-fa3-sm90a SOURCE "flashinfer-fa3/flashinfer_fa3_sm90a.cu" MIN_SM 90 FP_MODE PROD ONLY_SM90A)
infer_add_fatbin(NAME cutlass-fmha-sm90a SOURCE "cutlass-fmha-sm90a/cutlass_fmha_sm90a.cu" MIN_SM 90 FP_MODE PROD ONLY_SM90A CUTLASS)

# Compile-check all shared CUDA device headers across target architectures without embedding an
# extra fatbin into Rust or `fatbins.txt`.
set(_check_common_src "${CMAKE_BINARY_DIR}/_check_common_headers.cu")
set(_check_common_out "${CMAKE_BINARY_DIR}/_check_common_headers.fatbin")
set(_check_common_dep "${CMAKE_BINARY_DIR}/deps/_check_common_headers.d")
set(_check_common_report "${CMAKE_BINARY_DIR}/ptxas-report/_check_common_headers.json")
file(GLOB _infer_common_headers CONFIGURE_DEPENDS "${INFER_KERNELS_DIR}/common/*.cuh")
file(WRITE "${_check_common_src}" [=[
#include "common/canonical_fp8.cuh"
#include "common/convert.cuh"
#include "common/math.cuh"
#include "common/mma.cuh"
#include "common/pdl.cuh"
#include "common/reduce.cuh"

extern "C" __global__ void _infer_common_headers_smoke(
    float* out,
    const float* in,
    const uint16_t* in_bf16,
    const uint8_t* in_fp8,
    const int* page_table) {
    __shared__ float shared[infer_cuda::WARP_SIZE];
    __shared__ uint8_t tile[512];
    __shared__ __half htile[512];
    infer_cuda::await_predecessor();
    const int tid = static_cast<int>(threadIdx.x);
    float v = in[tid];
    v += infer_cuda::sigmoid_f(v) + infer_cuda::silu_f(v) + infer_cuda::silu_f32(v);
    v += infer_cuda::safe_exp2(v) + infer_cuda::canonical_exp(v);
    v += infer_cuda::bf16_to_f32(in_bf16[tid]);
    const uint16_t b = infer_cuda::f32_to_bf16(v);
    const uint32_t pb = infer_cuda::pack_bf16(b, b);
    const uint32_t pb2 = infer_cuda::pack_bf16x2(v, -v);
    const uint32_t ph2 = infer_cuda::pack_f162(v, -v);
    v += infer_cuda::fp8_e4m3_to_f32_sw(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32_sat(in_fp8[tid]);
    v += infer_cuda::fp8_e4m3_to_f32_ext(in_fp8[tid]);
    const float2 p0 = infer_cuda::fp8x2_to_f32x2(static_cast<uint16_t>(pb & 0xFFFFu));
    const float2 p1 = infer_cuda::fp8x2_to_f32x2_ext(static_cast<uint16_t>(pb2 & 0xFFFFu));
    const unsigned wp = infer_cuda::widen_pair(static_cast<unsigned short>(pb & 0xFFFFu));
    const float2 pair_h = infer_cuda::add_pair(p0, p1);
    const float2 wval = infer_cuda::weighted_value(htile, in, 0, tid & 255, 1.0f);
    const int kidx = infer_cuda::key_layout(tid & 255);
    const float q8v[8] = {v, v, v, v, v, v, v, v};
    const float2 d8 = infer_cuda::dot_eight(q8v, htile + (kidx & 248), 1.0f);
    const uint8_t q8 = infer_cuda::f32_to_fp8_e4m3(pair_h.x + pair_h.y + wval.x + d8.x);
    const uint16_t q8x2 = infer_cuda::f32x2_to_fp8x2_e4m3(wval.y, d8.y);
    const uint8_t q4 = infer_cuda::f32_to_fp4_e2m1(v);
    v += infer_cuda::fp4_e2m1_to_f32(static_cast<uint32_t>(q4));
    v += static_cast<float>(q8) + static_cast<float>(q8x2) + static_cast<float>((ph2 ^ wp) & 1u);
    v = infer_cuda::block_sum(v, shared);
    v = infer_cuda::block_max(v, shared);
    v = infer_cuda::block_sum_reusable(v, shared);
    const int prow = infer_cuda::paged_kv_row(page_table, 0, 32, 32);
    const uint32_t saddr = infer_cuda::smem_u32(tile);
    const uint64_t desc = infer_cuda::make_desc_sw128(saddr + infer_cuda::sw128_off(tid & 7, 0));
    infer_cuda::cp_async_cg_16(saddr, in, tid == 0);
    infer_cuda::cp_async_commit();
    infer_cuda::cp_async_wait<0>();
    uint32_t a[4] = {0u, 0u, 0u, 0u};
    uint32_t c2[2] = {0u, 0u};
    infer_cuda::ldmatrix_x4(a, saddr);
    infer_cuda::ldmatrix_x4(a[0], a[1], a[2], a[3], tile);
    infer_cuda::ldmatrix_x4_trans(a, saddr);
    infer_cuda::ldmatrix_x4_trans(a[0], a[1], a[2], a[3], tile);
    infer_cuda::ldmatrix_x2(c2, saddr);
    infer_cuda::ldmatrix_x2(c2[0], c2[1], saddr);
    infer_cuda::ldmatrix_x2_trans(c2, saddr);
    float d4[4] = {v, 0.0f, 0.0f, 0.0f};
    infer_cuda::mma_bf16_m16n8k16(d4, a, c2);
    infer_cuda::mma_f16_m16n8k16(d4, a[0], a[1], a[2], a[3], c2[0], c2[1]);
    infer_cuda::mma_fp8_m16n8k32(d4[0], d4[1], d4[2], d4[3], a[0], a[1], a[2], a[3], c2[0], c2[1]);
    float d32[32] = {0.0f};
    infer_cuda::wgmma_fence();
    infer_cuda::wgmma_bf16_ss<0>(d32, desc, desc);
    infer_cuda::wgmma_bf16_rs_mn<1>(d32, a, desc);
    infer_cuda::wgmma_commit();
    infer_cuda::wgmma_wait<0>();
    out[tid] = d4[0] + d32[0] + static_cast<float>(prow);
}
]=])
_infer_build_gencode(75 TRUE _check_common_gencode)
set(_check_common_flags
    ${_infer_common_nvcc_flags}
    "-Xptxas=-v,--warn-on-spills"
    "${_infer_host_strict_flag}"
    -I "${INFER_KERNELS_DIR}"
    ${_check_common_gencode}
)
add_custom_command(
    OUTPUT "${_check_common_out}"
    COMMAND "${INFER_PYTHON}" "${INFER_NVCC_COMPILE_SCRIPT}"
        --nvcc "${INFER_NVCC}"
        --target "common-headers"
        --source "${_check_common_src}"
        --output "${_check_common_out}"
        --depfile "${_check_common_dep}"
        --report "${_check_common_report}"
        --launcher "${INFER_NVCC_LAUNCHER}"
        --allow-spill-bytes "${INFER_ALLOW_SPILL_BYTES}"
        --
        ${_check_common_flags}
    DEPENDS "${_check_common_src}" ${_infer_common_headers} "${INFER_NVCC_COMPILE_SCRIPT}"
    DEPFILE "${_check_common_dep}"
    COMMENT "Checking shared CUDA device headers"
    VERBATIM
)

string(JOIN ",\n" _compile_db_body ${_infer_compile_db_entries})
file(WRITE "${CMAKE_BINARY_DIR}/compile_commands.json" "[\n${_compile_db_body}\n]\n")

# The fatbins this build declares, one path per line: the build script digests exactly these, so a
# stale artifact left in the output directory by another branch never changes the digest.
string(JOIN "\n" _fatbin_manifest ${_infer_all_outputs})
file(WRITE "${CMAKE_BINARY_DIR}/fatbins.txt" "${_fatbin_manifest}\n")

add_custom_target(infer_fatbins ALL DEPENDS ${_infer_all_outputs} "${_check_common_out}")
