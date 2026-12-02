#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

// Softmax cross-entropy and its gradient, one row of logits per block, IN PLACE:
//
//     lse          = log(sum over c < V of exp(logits[c]))
//     row_loss     = lse - logits[target]
//     logits[c]   <- (softmax[c] - (c == target)) * grad_scale        for c <  V
//     logits[c]   <- 0                                                for c >= V
//
// So after the kernel the logits buffer IS dLogits. The logits are never needed again: softmax
// is the only thing the backward wants from them, and that is what was just written.
//
// Vp is the padded vocabulary (the row length, a multiple of 128 so the head GEMMs tile it);
// V is the real one. Columns >= V take no part in the softmax and get a zero gradient, so the
// padded rows of the embedding table never move.
//
// grad_scale = loss_scale / (number of rows). The 1 / rows makes the loss a mean. The loss scale
// is what keeps the gradient representable as a half: at initialisation softmax is about 1 / V
// = 2e-5 per column, and 2e-5 / 1024 rows is far below the smallest half (6e-8). The optimiser
// divides the scale back out of the float parameter gradients.
//
// A row is Vp halves (100 KB for GPT-2), too big for shared memory, so it is read twice:
//   pass 1  running max and sum(exp(x - max)) per thread ("online" log-sum-exp: when a bigger
//           max shows up, the sum so far is rescaled once), merged over the block;
//   pass 2  exp(x - lse), minus one at the target, written back.
// Each thread takes 16-byte chunks (8 logits) c = tid, tid + 256, ...

constexpr int CE_THREADS = 256;
constexpr int CE_WARPS   = CE_THREADS / 32;
constexpr unsigned int CE_MASK = 0xffffffff;

// logits must be 16-byte aligned (cudaMalloc guarantees this), Vp a multiple of 8.
__global__ __launch_bounds__(CE_THREADS) void cross_entropy(half* __restrict__ logits, const int* __restrict__ targets, float* __restrict__ row_loss,
    const int V, const int Vp, const float grad_scale) {
    __shared__ float s_max[CE_WARPS];
    __shared__ float s_sum[CE_WARPS];
    __shared__ float s_lse;

    const int tid = threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row = blockIdx.x;
    half* p = logits + static_cast<size_t>(row) * Vp;

    const int target = targets[row];
    const int chunks = Vp >> 3;

    // ---- pass 1: m = max seen so far, s = sum of exp(x - m) over what this thread has seen ----
    float m = -CUDART_INF_F;
    float s = 0.0f;

    for (int c = tid; c < chunks; c += CE_THREADS) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (c << 3));
        const unsigned int w[4] = { v.x, v.y, v.z, v.w };
        const int col = c << 3;

        // Little-endian: element 0 is the low 16 bits of .x. Padded columns count as -inf.
        float x[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i]     = (col + 2 * i     < V) ? __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu))) : -CUDART_INF_F;
            x[2 * i + 1] = (col + 2 * i + 1 < V) ? __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)))     : -CUDART_INF_F;
        }

        const float cm = fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])));

        // A chunk that is all padding has cm = -inf and adds nothing. (It must be skipped, not
        // added: with m still at -inf, x - m would be -inf - -inf.)
        if (cm > -CUDART_INF_F) {
            if (cm > m) {
                s *= expf(m - cm);      // first time: s = 0 * exp(-inf) = 0
                m = cm;
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s += expf(x[i] - m);
            }
        }
    }

    // ---- merge (m, s) pairs: within the warp, then the 8 warps ----
    // Two pairs combine as: new max = the larger max, and each sum is rescaled to it. A side
    // whose max already is the new max is left alone, which also covers a pair that is still
    // (-inf, 0) on both sides.
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        const float om = __shfl_xor_sync(CE_MASK, m, i);
        const float os = __shfl_xor_sync(CE_MASK, s, i);
        const float nm = fmaxf(m, om);

        s = ((m == nm) ? s : s * expf(m - nm)) + ((om == nm) ? os : os * expf(om - nm));
        m = nm;
    }

    if (lane == 0) {
        s_max[warp] = m;
        s_sum[warp] = s;
    }

    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int i = 1; i < CE_WARPS; ++i) {
            const float om = s_max[i];
            const float os = s_sum[i];
            const float nm = fmaxf(m, om);

            s = ((m == nm) ? s : s * expf(m - nm)) + ((om == nm) ? os : os * expf(om - nm));
            m = nm;
        }

        const float lse = m + logf(s);

        // Nothing has been written to the row yet, so this still is the target's logit.
        row_loss[row] = lse - __half2float(p[target]);
        s_lse = lse;
    }

    __syncthreads();

    const float lse = s_lse;

    // ---- pass 2: the gradient, written over the logits ----
    for (int c = tid; c < chunks; c += CE_THREADS) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + (c << 3));
        const unsigned int w[4] = { v.x, v.y, v.z, v.w };
        const int col = c << 3;

        float x[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i]     = __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
            x[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float soft = expf(x[i] - lse);
            const float hot  = (col + i == target) ? 1.0f : 0.0f;

            x[i] = (col + i < V) ? (soft - hot) * grad_scale : 0.0f;
        }

        unsigned int o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int lo = __half_as_ushort(__float2half(x[2 * i]));
            const unsigned int hi = __half_as_ushort(__float2half(x[2 * i + 1]));
            o[i] = lo | (hi << 16);
        }

        *reinterpret_cast<uint4*>(p + (c << 3)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// logits [M, Vp] (half) -> dLogits in place;  row_loss [M] (float, unscaled: mean it for the loss).
// targets [M], each in [0, V).
cudaError_t cross_entropy_launcher(half* logits, const int* targets, float* row_loss, const int M, const int V, const int Vp, const float grad_scale, cudaStream_t stream = 0) {
    if ((Vp % 8 != 0) || (V < 1) || (V > Vp)) { return cudaErrorInvalidValue; }

    dim3 tpb(CE_THREADS);
    dim3 bpg(M);

    cross_entropy<<<bpg, tpb, 0, stream>>>(logits, targets, row_loss, V, Vp, grad_scale);
    return cudaGetLastError();
}
