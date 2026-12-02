#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

// Pick the next token of every row from its logits, on the device, in one pass:
//
//     token = argmax over c < V of ( logits[c] + temperature * G_c ),      G_c = -log(-log(u_c))
//
// This is the Gumbel-max trick: with independent uniform u_c, that argmax is distributed
// EXACTLY as a sample from softmax(logits / temperature). So sampling needs no softmax, no
// cumulative sum and no sort, just a maximum. temperature = 0 leaves the plain argmax (greedy).
//
// Doing it here matters for batched decode: 128 rows of 50304 logits are 13 MB per step, and
// the alternative is to ship that to the host and scan it there every token.
//
// u_c is a hash of (seed, row, column), the 32-bit finaliser of MurmurHash3. Give every decode
// step a different seed. Columns >= V (vocabulary padding) are never chosen.
//
// One block per row; each thread takes 16-byte chunks (8 logits) c = tid, tid + 256, ...

constexpr int SMP_THREADS = 256;
constexpr int SMP_WARPS   = SMP_THREADS / 32;
constexpr unsigned int SMP_MASK = 0xffffffff;

// logits must be 16-byte aligned (cudaMalloc guarantees this), Vp a multiple of 8.
__global__ __launch_bounds__(SMP_THREADS) void sample_tokens(const half* __restrict__ logits, int* __restrict__ tokens, const int V, const int Vp,
    const float temperature, const unsigned int seed) {
    __shared__ float s_val[SMP_WARPS];
    __shared__ int   s_idx[SMP_WARPS];

    const int tid = threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row = blockIdx.x;
    const half* p = logits + static_cast<size_t>(row) * Vp;

    const int chunks = Vp >> 3;
    const unsigned int row_key = (static_cast<unsigned int>(row) * static_cast<unsigned int>(Vp)) ^ (seed * 0x9E3779B9u);

    float best = -CUDART_INF_F;
    int best_idx = 0;

    for (int c = tid; c < chunks; c += SMP_THREADS) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (c << 3));
        const unsigned int w[4] = { v.x, v.y, v.z, v.w };
        const int col = c << 3;

        // Little-endian: element 0 is the low 16 bits of .x.
        float x[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i]     = __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
            x[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
        }

        if (temperature > 0.0f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned int h = row_key + static_cast<unsigned int>(col + i);
                h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;

                const float u = (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);     // strictly inside (0, 1)
                x[i] -= temperature * logf(-logf(u));
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((col + i < V) && (x[i] > best)) {
                best = x[i];
                best_idx = col + i;
            }
        }
    }

    // ---- reduce (value, index): the larger value wins, the smaller index on a tie ----
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        const float ov = __shfl_xor_sync(SMP_MASK, best, i);
        const int   oi = __shfl_xor_sync(SMP_MASK, best_idx, i);

        if ((ov > best) || ((ov == best) && (oi < best_idx))) {
            best = ov;
            best_idx = oi;
        }
    }

    if (lane == 0) {
        s_val[warp] = best;
        s_idx[warp] = best_idx;
    }

    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int i = 1; i < SMP_WARPS; ++i) {
            const float ov = s_val[i];
            const int   oi = s_idx[i];

            if ((ov > best) || ((ov == best) && (oi < best_idx))) {
                best = ov;
                best_idx = oi;
            }
        }

        tokens[row] = best_idx;
    }
}

// logits [M, Vp] (half) -> tokens [M], each in [0, V).  temperature 0 = greedy.
cudaError_t sample_tokens_launcher(const half* logits, int* tokens, const int M, const int V, const int Vp, const float temperature, const unsigned int seed, cudaStream_t stream = 0) {
    if ((Vp % 8 != 0) || (V < 1) || (V > Vp)) { return cudaErrorInvalidValue; }

    dim3 tpb(SMP_THREADS);
    dim3 bpg(M);

    sample_tokens<<<bpg, tpb, 0, stream>>>(logits, tokens, V, Vp, temperature, seed);
    return cudaGetLastError();
}
