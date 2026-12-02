#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Backward of X0[row, :] = wte[tokens[row], :] + wpe[row % T, :], given dX0 [M, D] (half).
// Both outputs are parameter gradients, so float.
//
// Position table: row t of dwpe is the sum of the B rows of dX0 that sit at position t. Every
// output element belongs to exactly one thread, so this is a plain sum that OVERWRITES dwpe.
//
// Token table: row r of dX0 goes to row tokens[r] of dwte. The same token usually appears many
// times in a batch, so several threads want the same output row at once: that is what the
// atomic add is for. It ADDS to dwte, because dwte already holds the head's contribution
// (dLogits^T Y, written by the dW GEMM): the token table is used at both ends of the model and
// its gradient is the sum of the two. Run it after that GEMM.
//
// As in the forward, a thread owns one 16-byte chunk (8 halves) of one row.

constexpr int EMB_BWD_THREADS = 256;

// dX must be 16-byte aligned (cudaMalloc guarantees this), D a multiple of 8.
__global__ __launch_bounds__(EMB_BWD_THREADS) void embedding_bwd_tok(const int* __restrict__ tokens, const half* __restrict__ dX, float* __restrict__ dwte, const int M, const int D) {
    const int chunks_per_row = D >> 3;

    const int chunk = blockIdx.x * EMB_BWD_THREADS + threadIdx.x;
    const int row = chunk / chunks_per_row;
    const int col = (chunk - row * chunks_per_row) << 3;

    if (row >= M) { return; }

    const uint4 v = *reinterpret_cast<const uint4*>(dX + static_cast<size_t>(row) * D + col);
    const unsigned int w[4] = { v.x, v.y, v.z, v.w };

    float* dst = dwte + static_cast<size_t>(tokens[row]) * D + col;

    // Little-endian: element 0 is the low 16 bits of .x.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        atomicAdd(dst + 2 * i,     __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu))));
        atomicAdd(dst + 2 * i + 1, __half2float(__ushort_as_half((unsigned short)(w[i] >> 16))));
    }
}

// dwpe must be 16-byte aligned.
__global__ __launch_bounds__(EMB_BWD_THREADS) void embedding_bwd_pos(const half* __restrict__ dX, float* __restrict__ dwpe, const int B, const int T, const int D) {
    const int chunks_per_row = D >> 3;

    const int chunk = blockIdx.x * EMB_BWD_THREADS + threadIdx.x;
    const int t = chunk / chunks_per_row;
    const int col = (chunk - t * chunks_per_row) << 3;

    if (t >= T) { return; }

    float sum[8] = {0.0f};

    for (int b = 0; b < B; ++b) {
        const uint4 v = *reinterpret_cast<const uint4*>(dX + (static_cast<size_t>(b) * T + t) * D + col);
        const unsigned int w[4] = { v.x, v.y, v.z, v.w };

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum[2 * i]     += __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
            sum[2 * i + 1] += __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
        }
    }

    float4* dst = reinterpret_cast<float4*>(dwpe + static_cast<size_t>(t) * D + col);
    dst[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    dst[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
}

// dwte [Vp, D] (float) += dX [M, D] rows scattered by tokens [M].
cudaError_t embedding_bwd_tok_launcher(const int* tokens, const half* dX, float* dwte, const int M, const int D, cudaStream_t stream = 0) {
    if (D % 8 != 0) { return cudaErrorInvalidValue; }

    const long long chunks = (long long)M * (D >> 3);

    dim3 tpb(EMB_BWD_THREADS);
    dim3 bpg((unsigned int)((chunks + EMB_BWD_THREADS - 1) / EMB_BWD_THREADS));

    embedding_bwd_tok<<<bpg, tpb, 0, stream>>>(tokens, dX, dwte, M, D);
    return cudaGetLastError();
}

// dwpe [T, D] (float) = sum over the B sequences of dX [B * T, D]. Rows of the table past T are not touched.
cudaError_t embedding_bwd_pos_launcher(const half* dX, float* dwpe, const int B, const int T, const int D, cudaStream_t stream = 0) {
    if (D % 8 != 0) { return cudaErrorInvalidValue; }

    const long long chunks = (long long)T * (D >> 3);

    dim3 tpb(EMB_BWD_THREADS);
    dim3 bpg((unsigned int)((chunks + EMB_BWD_THREADS - 1) / EMB_BWD_THREADS));

    embedding_bwd_pos<<<bpg, tpb, 0, stream>>>(dX, dwpe, B, T, D);
    return cudaGetLastError();
}
