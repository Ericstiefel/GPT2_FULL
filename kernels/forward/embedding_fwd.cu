#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// The first thing the model does with a batch of token ids:
//
//     X0[row, :] = wte[tokens[row], :] + wpe[row % T, :]            row = b * T + t
//
// wte [Vp, D] is the token table (the same matrix the head multiplies by at the other end),
// wpe [Tmax, D] the position table.
//
// A thread owns one 16-byte chunk (8 halves) of one output row. Chunks are numbered straight
// through the output, so a warp writes 512 contiguous bytes.

constexpr int EMB_THREADS = 256;

// wte / wpe / out must be 16-byte aligned (cudaMalloc guarantees this), D a multiple of 8.
__global__ __launch_bounds__(EMB_THREADS) void embedding_fwd(const int* __restrict__ tokens, const half* __restrict__ wte, const half* __restrict__ wpe,
    half* __restrict__ out, const int M, const int T, const int D) {
    const int chunks_per_row = D >> 3;

    const int chunk = blockIdx.x * EMB_THREADS + threadIdx.x;
    const int row = chunk / chunks_per_row;
    const int col = (chunk - row * chunks_per_row) << 3;

    if (row >= M) { return; }

    const int tok = tokens[row];
    const int pos = row % T;

    const uint4 a = *reinterpret_cast<const uint4*>(wte + static_cast<size_t>(tok) * D + col);
    const uint4 b = *reinterpret_cast<const uint4*>(wpe + static_cast<size_t>(pos) * D + col);

    const unsigned int wa[4] = { a.x, a.y, a.z, a.w };
    const unsigned int wb[4] = { b.x, b.y, b.z, b.w };
    unsigned int o[4];

    // Little-endian: element 0 is the low 16 bits of .x.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = __half2float(__ushort_as_half((unsigned short)(wa[i] & 0xffffu))) + __half2float(__ushort_as_half((unsigned short)(wb[i] & 0xffffu)));
        const float hi = __half2float(__ushort_as_half((unsigned short)(wa[i] >> 16)))     + __half2float(__ushort_as_half((unsigned short)(wb[i] >> 16)));

        o[i] = (unsigned int)__half_as_ushort(__float2half(lo)) | ((unsigned int)__half_as_ushort(__float2half(hi)) << 16);
    }

    *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * D + col) = make_uint4(o[0], o[1], o[2], o[3]);
}

// The decode version: every row is a different sequence at its own position, so the position
// comes from an array instead of from the row number.
//
//     X0[row, :] = wte[tokens[row], :] + wpe[positions[row], :]
__global__ __launch_bounds__(EMB_THREADS) void embedding_fwd_at(const int* __restrict__ tokens, const int* __restrict__ positions, const half* __restrict__ wte, const half* __restrict__ wpe,
    half* __restrict__ out, const int M, const int D) {
    const int chunks_per_row = D >> 3;

    const int chunk = blockIdx.x * EMB_THREADS + threadIdx.x;
    const int row = chunk / chunks_per_row;
    const int col = (chunk - row * chunks_per_row) << 3;

    if (row >= M) { return; }

    const int tok = tokens[row];
    const int pos = positions[row];

    const uint4 a = *reinterpret_cast<const uint4*>(wte + static_cast<size_t>(tok) * D + col);
    const uint4 b = *reinterpret_cast<const uint4*>(wpe + static_cast<size_t>(pos) * D + col);

    const unsigned int wa[4] = { a.x, a.y, a.z, a.w };
    const unsigned int wb[4] = { b.x, b.y, b.z, b.w };
    unsigned int o[4];

    // Little-endian: element 0 is the low 16 bits of .x.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = __half2float(__ushort_as_half((unsigned short)(wa[i] & 0xffffu))) + __half2float(__ushort_as_half((unsigned short)(wb[i] & 0xffffu)));
        const float hi = __half2float(__ushort_as_half((unsigned short)(wa[i] >> 16)))     + __half2float(__ushort_as_half((unsigned short)(wb[i] >> 16)));

        o[i] = (unsigned int)__half_as_ushort(__float2half(lo)) | ((unsigned int)__half_as_ushort(__float2half(hi)) << 16);
    }

    *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * D + col) = make_uint4(o[0], o[1], o[2], o[3]);
}

// tokens [M], positions [M]  ->  out [M, D]
cudaError_t embedding_fwd_at_launcher(const int* tokens, const int* positions, const half* wte, const half* wpe, half* out, const int M, const int D, cudaStream_t stream = 0) {
    if (D % 8 != 0) { return cudaErrorInvalidValue; }

    const long long chunks = (long long)M * (D >> 3);

    dim3 tpb(EMB_THREADS);
    dim3 bpg((unsigned int)((chunks + EMB_THREADS - 1) / EMB_THREADS));

    embedding_fwd_at<<<bpg, tpb, 0, stream>>>(tokens, positions, wte, wpe, out, M, D);
    return cudaGetLastError();
}

// tokens [M] with M = B * T, each in [0, Vp);  wte [Vp, D], wpe [>= T, D]  ->  out [M, D]
cudaError_t embedding_fwd_launcher(const int* tokens, const half* wte, const half* wpe, half* out, const int M, const int T, const int D, cudaStream_t stream = 0) {
    if ((D % 8 != 0) || (M % T != 0)) { return cudaErrorInvalidValue; }

    const long long chunks = (long long)M * (D >> 3);

    dim3 tpb(EMB_THREADS);
    dim3 bpg((unsigned int)((chunks + EMB_THREADS - 1) / EMB_THREADS));

    embedding_fwd<<<bpg, tpb, 0, stream>>>(tokens, wte, wpe, out, M, T, D);
    return cudaGetLastError();
}
