cmake_minimum_required(VERSION 3.20)
project(infer_cuda_kernels LANGUAGES NONE)

set(INFER_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(INFER_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
set(INFER_KERNEL_API_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-api/include")
set(INFER_FLASHINFER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer/include")
set(INFER_FLASH_ATTENTION_3_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flash-attention-3")
set(INFER_DEEPGEMM_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deepgemm/deep_gemm/include")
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
    set(_probe_cu "${INFER_KERNELS_DIR}/common/nvcc_probe.cu")
    set(_probe_out "${CMAKE_BINARY_DIR}/_infer_probe.fatbin")
    execute_process(
        COMMAND ${ARGN} "${_probe_cu}" "-o" "${_probe_out}"
        OUTPUT_VARIABLE _stdout
        ERROR_VARIABLE _stderr
        RESULT_VARIABLE _rc
    )
    file(REMOVE "${_probe_out}")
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

if(CMAKE_HOST_WIN32)
    # MSVC only preprocesses device code here. Vendored headers need its conforming preprocessor
    # and a truthful `__cplusplus`.
    set(_infer_host_strict_flag "")
    list(APPEND _infer_common_nvcc_flags "-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus"
        -include "${INFER_KERNELS_DIR}/common/msvc.h"
        # With MSVC as the host compiler nvcc also reports these inside instantiated templates:
        # names only an untaken `if constexpr` branch uses (177, 550), and CUTLASS's and FlashInfer's
        # deprecated calls (1444) and captured bindings (3357). The Linux build checks the same
        # sources without this list.
        "-diag-suppress=177,550,1444,3357")

    # MSVC has no 128-bit integer, and one DeepGEMM helper that no kernel here uses stores one. The
    # vendored headers stay as upstream wrote them, so this build reads a copy without the helper.
    set(INFER_DEEPGEMM_MSVC_DIR "${CMAKE_BINARY_DIR}/deepgemm-msvc")
    set(_ld_st "deep_gemm/ptx/ld_st.cuh")
    set(_int128_store [==[
CUTLASS_DEVICE void st_shared(const __int128_t* ptr, __int128_t val) {
    asm volatile("st.shared.b128 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "q"(val));
}
]==])
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${INFER_DEEPGEMM_INCLUDE_DIR}/${_ld_st}")
    file(READ "${INFER_DEEPGEMM_INCLUDE_DIR}/${_ld_st}" _ld_st_upstream)
    string(REPLACE "${_int128_store}" "" _ld_st_msvc "${_ld_st_upstream}")
    if(_ld_st_msvc STREQUAL _ld_st_upstream)
        message(FATAL_ERROR "DeepGEMM's ${_ld_st} no longer has the 128-bit store; drop this copy")
    endif()
    file(CONFIGURE OUTPUT "${INFER_DEEPGEMM_MSVC_DIR}/${_ld_st}" CONTENT "${_ld_st_msvc}" @ONLY)
else()
    set(_infer_host_strict_flag "-Xcompiler=-Wall,-Wextra,-Wshadow,-Wconversion,-Werror")
endif()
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
        "SM90_PTX;ONLY_SM90A;INCLUDE_KERNEL_API;NO_ASSERT;FLASHINFER;FLASH_ATTENTION_3;DEEPGEMM;CUTLASS"
        "NAME;SOURCE;MIN_SM;FP_MODE;SPILL_BYTES"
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
        list(APPEND _flags ${_infer_strict_fp_flags} "-Xptxas=-v,--warn-on-spills" ${_infer_host_strict_flag})
    elseif(ARG_FP_MODE STREQUAL "FAST_MATH")
        # Third-party vendored FlashInfer (`d64` on `sm_100a`) allocates a single 8B local reload slot.
        set(_target_spill_limit "8")
        list(APPEND _flags --use_fast_math "-Xptxas=-v")
    elseif(ARG_FP_MODE STREQUAL "PROD" AND ARG_SPILL_BYTES)
        # Warnings are errors here, so a target with a stated spill limit leaves it to the script.
        list(APPEND _flags "-Xptxas=-v" ${_infer_host_strict_flag})
    elseif(ARG_FP_MODE STREQUAL "PROD")
        list(APPEND _flags "-Xptxas=-v,--warn-on-spills" ${_infer_host_strict_flag})
    else()
        message(FATAL_ERROR "Unknown FP_MODE `${ARG_FP_MODE}` for ${ARG_NAME}")
    endif()
    if(ARG_SPILL_BYTES)
        set(_target_spill_limit "${ARG_SPILL_BYTES}")
    endif()

    # Vendored third-party headers are system includes: their warnings are upstream's.
    if(ARG_FLASHINFER)
        list(APPEND _flags
            -isystem "${INFER_FLASHINFER_INCLUDE_DIR}"
            -isystem "${INFER_KERNELS_DIR}/flashinfer-prefill"
        )
    endif()
    if(ARG_FLASH_ATTENTION_3)
        list(APPEND _flags -isystem "${INFER_FLASH_ATTENTION_3_DIR}")
    endif()
    if(ARG_DEEPGEMM)
        list(APPEND _flags --expt-extended-lambda)
        if(CMAKE_HOST_WIN32)
            list(APPEND _flags -isystem "${INFER_DEEPGEMM_MSVC_DIR}")
        endif()
        list(APPEND _flags -isystem "${INFER_DEEPGEMM_INCLUDE_DIR}")
    endif()
    if(ARG_NO_ASSERT)
        # A device `assert` is a call, and `ptxas` serializes every asynchronous tensor-core
        # operation of a kernel that contains one (advisory C7510).
        list(APPEND _flags -DNDEBUG)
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

infer_add_fatbin(NAME block-residual-ops SOURCE "block-residual-ops/block_residual_ops.cu" MIN_SM 75 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME expert-ops SOURCE "expert-ops/expert_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME hyper-ops SOURCE "hyper-ops/hyper_ops.cu" MIN_SM 75 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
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
infer_add_fatbin(NAME vocoder-ops SOURCE "vocoder-ops/vocoder_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME talker-ops SOURCE "talker-ops/talker_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)

infer_add_fatbin(NAME image-preprocess SOURCE "image-preprocess/preprocess_batch.cu" MIN_SM 75 FP_MODE STRICT)
infer_add_fatbin(NAME simt-attention SOURCE "simt-attention/simt_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME shared-attention SOURCE "shared-attention/shared_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME vector-attention SOURCE "vector-attention/vector_attention.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)
infer_add_fatbin(NAME vector-attention-combined SOURCE "vector-attention-combined/v-combined.cu" MIN_SM 80 FP_MODE STRICT SM90_PTX)

infer_add_fatbin(NAME flashinfer-prefill SOURCE "flashinfer-prefill/flashinfer_prefill.cu" MIN_SM 80 FP_MODE FAST_MATH SM90_PTX FLASHINFER INCLUDE_KERNEL_API)
infer_add_fatbin(NAME flashinfer-qsa SOURCE "flashinfer-qsa/flashinfer_qsa.cu" MIN_SM 80 FP_MODE FAST_MATH SM90_PTX FLASHINFER)

infer_add_fatbin(NAME cutlass-fmha SOURCE "cutlass-fmha/cutlass_fmha.cu" MIN_SM 80 FP_MODE PROD CUTLASS)

# Upstream's own `d128` kernels hold four 4B values on the stack, with upstream's scheduler as well.
infer_add_fatbin(NAME flashinfer-fa3-sm90a SOURCE "flashinfer-fa3/flashinfer_fa3_sm90a.cu" MIN_SM 90 FP_MODE FAST_MATH SPILL_BYTES 16 ONLY_SM90A NO_ASSERT FLASHINFER CUTLASS)
# The producer threads of the gathered kernels keep up to 72 bytes on the stack between tiles: upstream
# gives them 24 registers. The threads that compute spill nothing.
infer_add_fatbin(NAME flash-attention-3-sm90a SOURCE "flash-attention-3/flash_attention_3_sm90a.cu" MIN_SM 90 FP_MODE FAST_MATH SPILL_BYTES 72 ONLY_SM90A NO_ASSERT FLASH_ATTENTION_3 CUTLASS)
infer_add_fatbin(NAME cutlass-fmha-sm90a SOURCE "cutlass-fmha-sm90a/cutlass_fmha_sm90a.cu" MIN_SM 90 FP_MODE PROD ONLY_SM90A CUTLASS)
# The 256x128 tile accumulates twice in every math thread and keeps 36 bytes on the stack.
infer_add_fatbin(NAME deepgemm-sm90a SOURCE "deepgemm-sm90a/block_fp8.cu" MIN_SM 90 FP_MODE PROD SPILL_BYTES 36 ONLY_SM90A NO_ASSERT DEEPGEMM CUTLASS)

# Compile-check all shared CUDA device headers across target architectures without embedding an
# extra fatbin into Rust or `fatbins.txt`.
set(_check_common_src "${INFER_KERNELS_DIR}/common/check_headers.cu")
set(_check_common_out "${CMAKE_BINARY_DIR}/_check_common_headers.fatbin")
set(_check_common_dep "${CMAKE_BINARY_DIR}/deps/_check_common_headers.d")
set(_check_common_report "${CMAKE_BINARY_DIR}/ptxas-report/_check_common_headers.json")
file(GLOB _infer_common_headers CONFIGURE_DEPENDS "${INFER_KERNELS_DIR}/common/*.cuh")
_infer_build_gencode(75 TRUE _check_common_gencode)
set(_check_common_flags
    ${_infer_common_nvcc_flags}
    "-Xptxas=-v,--warn-on-spills"
    ${_infer_host_strict_flag}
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
