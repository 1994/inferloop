// Gated-delta step, normalize, gates, prepared, scan, and ragged kernel entries.
#pragma once

extern "C" {

__global__ void rec_delta_step(
    float* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    rec_delta_step_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, blocks, state_is_bf16);
}

__global__ void rec_delta_step_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    rec_delta_step_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, blocks, state_is_bf16);
}

__global__ void __launch_bounds__(DELTA_TEAM_THREADS, 2) rec_delta_step_team(
    float* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    (void)dim;
    rec_delta_team_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, blocks, state_is_bf16);
}

__global__ void __launch_bounds__(DELTA_TEAM_THREADS, 2) rec_delta_step_team_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    void* __restrict__ snapshot,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int blocks,
    int state_is_bf16) {
    (void)dim;
    rec_delta_team_impl(out, state, snapshot, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, blocks, state_is_bf16);
}

__global__ void rec_normalize(
    float* __restrict__ normalized,
    const float* __restrict__ qkv,
    int lanes,
    int kh,
    int vh,
    int dim) {
    rec_normalize_impl(normalized, qkv, lanes, kh, vh, dim);
}

__global__ void rec_normalize_bf16(
    float* __restrict__ normalized,
    const uint16_t* __restrict__ qkv,
    int lanes,
    int kh,
    int vh,
    int dim) {
    rec_normalize_impl(normalized, qkv, lanes, kh, vh, dim);
}

__global__ void rec_gates(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    int lanes,
    int vh) {
    rec_gates_impl(betas, decays, beta, alpha, decay, bias, lanes, vh);
}

__global__ void rec_gates_bf16(
    float* __restrict__ betas,
    float* __restrict__ decays,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    int lanes,
    int vh) {
    rec_gates_impl(betas, decays, beta, alpha, decay, bias, lanes, vh);
}

__global__ void rec_delta_prepared(
    void* __restrict__ state,
    float* __restrict__ out,
    const float* __restrict__ qkv,
    const float* __restrict__ normalized,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_prepared_impl(state, out, qkv, normalized, betas, decays, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_prepared_bf16(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ normalized,
    const float* __restrict__ betas,
    const float* __restrict__ decays,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_prepared_impl(state, out, qkv, normalized, betas, decays, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_scan(
    void* __restrict__ state,
    float* __restrict__ out,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_scan_impl(state, out, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_scan_bf16(
    void* __restrict__ state,
    float* __restrict__ out,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ metadata,
    int kh,
    int vh,
    int key_run,
    int dim,
    int lanes,
    int state_is_bf16) {
    rec_delta_scan_impl(state, out, qkv, beta, alpha, decay, bias, metadata, kh, vh, key_run, dim, lanes, state_is_bf16);
}

__global__ void rec_delta_ragged(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int rows,
    int slots,
    int max_segments,
    int state_is_bf16,
    int chunked_segments) {
    rec_delta_ragged_impl(
        out, state, qkv, beta, alpha, decay, bias, header, row_meta, batch_info, kh, vh, key_run,
        dim, rows, slots, max_segments, state_is_bf16, chunked_segments);
}

__global__ void rec_delta_ragged_bf16(
    uint16_t* __restrict__ out,
    void* __restrict__ state,
    const uint16_t* __restrict__ qkv,
    const uint16_t* __restrict__ beta,
    const uint16_t* __restrict__ alpha,
    const float* __restrict__ decay,
    const float* __restrict__ bias,
    const int* __restrict__ header,
    const int* __restrict__ row_meta,
    const int* __restrict__ batch_info,
    int kh,
    int vh,
    int key_run,
    int dim,
    int rows,
    int slots,
    int max_segments,
    int state_is_bf16,
    int chunked_segments) {
    rec_delta_ragged_impl(
        out, state, qkv, beta, alpha, decay, bias, header, row_meta, batch_info, kh, vh, key_run,
        dim, rows, slots, max_segments, state_is_bf16, chunked_segments);
}

}  // extern "C"
