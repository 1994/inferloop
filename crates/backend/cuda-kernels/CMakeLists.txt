cmake_minimum_required(VERSION 3.24)
project(infer_cuda_kernels LANGUAGES NONE)

set(INFER_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(INFER_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
set(INFER_KERNEL_API_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-api/include")
set(INFER_FLASHINFER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer/include")
set(INFER_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass")
set(INFER_NVCC_COMPILE_SCRIPT "${INFER_REPO_ROOT}/tools/cuda/nvcc_compile.py")

set(INFER_NVCC "" CACHE FILEPATH "Path to the NVIDIA nvcc compiler driver")
set(INFER_PYTHON "" CACHE FILEPATH "Path to the Python 3 interpreter")
set(INFER_FATBIN_OUT_DIR "${CMAKE_BINARY_DIR}/fatbins" CACHE PATH "Output directory for .fatbin artifacts")
set(INFER_CUDA_ARCH_MODE "release" CACHE STRING "Build preset mode: release (multi-arch) or dev (single native SM)")
set(INFER_CUDA_ARCH "" CACHE STRING "Explicit target SM for dev mode (e.g. sm_120a or 120)")
set(INFER_NVCC_THREADS "1" CACHE STRING "Threads passed via --threads to each nvcc invocation")
set(INFER_ALLOW_SPILL_BYTES "0" CACHE STRING "Maximum allowed ptxas register spill bytes per kernel")
set(INFER_NVCC_LAUNCHER "" CACHE FILEPATH "Optional compiler cache launcher (sccache or ccache)")

if(NOT INFER_NVCC)
    find_program(_infer_nvcc_found NAMES nvcc HINTS /opt/cuda/bin /usr/local/cuda/bin REQUIRED)
    set(INFER_NVCC "${_infer_nvcc_found}")
endif()
if(NOT INFER_PYTHON)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(INFER_PYTHON "${Python3_EXECUTABLE}")
endif()
if(NOT INFER_NVCC_LAUNCHER)
    find_program(_infer_sccache NAMES sccache)
    if(_infer_sccache)
        set(INFER_NVCC_LAUNCHER "${_infer_sccache}")
    else()
        find_program(_infer_ccache NAMES ccache)
        if(_infer_ccache)
            set(INFER_NVCC_LAUNCHER "${_infer_ccache}")
        endif()
    endif()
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

function(_infer_probe_arch_suffix _sm _out_var)
    set(_probe_cu "${CMAKE_BINARY_DIR}/_probe_sm_${_sm}a.cu")
    set(_probe_out "${CMAKE_BINARY_DIR}/_probe_sm_${_sm}a.fatbin")
    file(WRITE "${_probe_cu}" "__global__ void _infer_arch_probe() {}\n")
    execute_process(
        COMMAND "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_${_sm}a,code=sm_${_sm}a"
                "${_probe_cu}" "-o" "${_probe_out}"
        OUTPUT_QUIET
        ERROR_QUIET
        RESULT_VARIABLE _probe_rc
    )
    file(REMOVE "${_probe_cu}" "${_probe_out}")
    if(_probe_rc EQUAL 0)
        set(${_out_var} TRUE PARENT_SCOPE)
    else()
        set(${_out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

_infer_probe_arch_suffix(90 _infer_has_90a)
_infer_probe_arch_suffix(100 _infer_has_100a)
_infer_probe_arch_suffix(120 _infer_has_120a)
_infer_probe_arch_suffix(121 _infer_has_121a)

function(_infer_probe_nvcc_flag _flag _out_var)
    set(_probe_cu "${CMAKE_BINARY_DIR}/_probe_flag.cu")
    set(_probe_out "${CMAKE_BINARY_DIR}/_probe_flag.fatbin")
    file(WRITE "${_probe_cu}" "__global__ void _infer_flag_probe() {}\n")
    execute_process(
        COMMAND "${INFER_NVCC}" --fatbin "-gencode" "arch=compute_90,code=sm_90"
                "${_flag}" "${_probe_cu}" "-o" "${_probe_out}"
        OUTPUT_QUIET
        ERROR_QUIET
        RESULT_VARIABLE _probe_rc
    )
    file(REMOVE "${_probe_cu}" "${_probe_out}")
    if(_probe_rc EQUAL 0)
        set(${_out_var} TRUE PARENT_SCOPE)
    else()
        set(${_out_var} FALSE PARENT_SCOPE)
    endif()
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
infer_add_fatbin(NAME core-ops SOURCE "core-ops/core_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME vision-ops SOURCE "vision-ops/vision_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME draft-ops SOURCE "draft-ops/draft_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME attention-ops SOURCE "attention-ops/attention_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX INCLUDE_KERNEL_API)
infer_add_fatbin(NAME recurrent-ops SOURCE "recurrent-ops/recurrent_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
infer_add_fatbin(NAME projection-ops SOURCE "projection-ops/projection_ops.cu" MIN_SM 80 FP_MODE PROD SM90_PTX)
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

string(JOIN ",\n" _compile_db_body ${_infer_compile_db_entries})
file(WRITE "${CMAKE_BINARY_DIR}/compile_commands.json" "[\n${_compile_db_body}\n]\n")

# The fatbins this build declares, one path per line: the build script digests exactly these, so a
# stale artifact left in the output directory by another branch never changes the digest.
string(JOIN "\n" _fatbin_manifest ${_infer_all_outputs})
file(WRITE "${CMAKE_BINARY_DIR}/fatbins.txt" "${_fatbin_manifest}\n")

add_custom_target(infer_fatbins ALL DEPENDS ${_infer_all_outputs})
