#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

// Attention for ONE new token per sequence, against that sequence's KV cache.
//
// Decode runs S sequences ("slots") side by side, each at its own position. For slot s the new
// token sits at position p = pos[s], and the cache already holds the keys and values of the
// p tokens before it. Per head:
//
//     write the new token's k and v into cache row p
//     score[j] = q . k_j / sqrt(64)            j = 0 .. p   (everything in the cache, itself included)
//     P        = softmax(score)
//     out      = sum_j P[j] v_j
//
// There is no mask: the cache only ever contains the past. And nothing here crosses slots, so
// sequences of different lengths decode in the same launch without seeing each other.
//
// Layouts:
//     qkv    [S, 3D]        this step's QKV rows:  Q | K | V, heads side by side inside each
//     cache  [S, Tc, 2D]    one layer's cache:     K | V per cached position
//     out    [S, D]
//
// One block per (head, slot), 256 threads. A head is 64 wide = 8 chunks of 16 bytes, so
//     c      = tid & 7      which chunk of the head (8 halves)
//     stripe = tid >> 3     which cached positions: stripe, stripe + 32, stripe + 64, ...
// The 8 threads of a stripe sit in neighbouring lanes and together read one position's whole
// 128-byte key (or value); a warp covers 4 positions at a time.
//
// The work is two walks over the cache: keys (scores into shared memory), then values. That
// read is the whole cost: 2 * 128 bytes per cached position per head, nothing like it per
// token in the weights. At long context this kernel, not the GEMMs, sets the decode speed.

constexpr int DEC_THREADS = 256;
constexpr int DEC_WARPS   = DEC_THREADS / 32;
constexpr int DEC_HEAD    = 64;                     // head width d = D / H
constexpr int DEC_STRIPES = DEC_THREADS / 8;        // 32
constexpr int DEC_MAX_T   = 1024;                   // longest cache (the score buffer in shared memory)
constexpr unsigned int DEC_MASK = 0xffffffff;

// qkv / cache must be 16-byte aligned (cudaMalloc guarantees this). pos[s] in [0, Tc).
// cache is read and written here, so it is not __restrict__.
__global__ __launch_bounds__(DEC_THREADS) void attention_decode(const half* __restrict__ qkv, half* cache, const int* __restrict__ pos, half* __restrict__ out,
    const int Tc, const int D) {
    __shared__ float s_q[DEC_HEAD];
    __shared__ float s_score[DEC_MAX_T];
    __shared__ float s_part[DEC_STRIPES][DEC_HEAD];
    __shared__ float s_red[DEC_WARPS];

    const int tid = threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int c = tid & 7;
    const int stripe = tid >> 3;

    const int head = blockIdx.x;
    const int slot = blockIdx.y;

    const int p = pos[slot];

    const half* row = qkv + static_cast<size_t>(slot) * 3 * D + head * DEC_HEAD;       // this head's q; k is D further, v is 2D further
    half* kv = cache + static_cast<size_t>(slot) * Tc * 2 * D + head * DEC_HEAD;        // this slot's cache, this head's k; v is D further
    const size_t kv_row = static_cast<size_t>(2) * D;                                   // halves per cached position

    // ---- the new token: q to shared memory, k and v appended to the cache ----
    if (tid < 8) {
        const uint4 q = *reinterpret_cast<const uint4*>(row + (c << 3));
        const unsigned int w[4] = { q.x, q.y, q.z, q.w };

        // Little-endian: element 0 is the low 16 bits of .x.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_q[(c << 3) + 2 * i]     = __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
            s_q[(c << 3) + 2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
        }

        *reinterpret_cast<uint4*>(kv + p * kv_row + (c << 3))     = *reinterpret_cast<const uint4*>(row + D + (c << 3));
        *reinterpret_cast<uint4*>(kv + p * kv_row + D + (c << 3)) = *reinterpret_cast<const uint4*>(row + 2 * D + (c << 3));
    }

    // After this, cache row p is there for every thread of the block, like rows 0 .. p-1.
    __syncthreads();

    float q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = s_q[(c << 3) + i];
    }

    // ---- walk 1, keys: score[j] = q . k_j * scale ----
    // Every thread makes the same number of trips (the shuffles need the whole warp there);
    // a stripe whose position is past p just contributes nothing.
    const float scale = 0.125f;     // 1 / sqrt(64)

    for (int j0 = 0; j0 <= p; j0 += DEC_STRIPES) {
        const int j = j0 + stripe;

        float dot = 0.0f;

        if (j <= p) {
            const uint4 k = *reinterpret_cast<const uint4*>(kv + j * kv_row + (c << 3));
            const unsigned int w[4] = { k.x, k.y, k.z, k.w };

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q[2 * i]     * __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
                dot += q[2 * i + 1] * __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
            }
        }

        // Add up the 8 chunks of the head: lanes c = 0 .. 7 of the stripe.
        dot += __shfl_xor_sync(DEC_MASK, dot, 1);
        dot += __shfl_xor_sync(DEC_MASK, dot, 2);
        dot += __shfl_xor_sync(DEC_MASK, dot, 4);

        if ((c == 0) && (j <= p)) { s_score[j] = dot * scale; }
    }

    __syncthreads();

    // ---- softmax over score[0 .. p]: max, then exp and sum. Thread tid takes j = tid, tid + 256, ... ----
    float m = -CUDART_INF_F;

    for (int j = tid; j <= p; j += DEC_THREADS) {
        m = fmaxf(m, s_score[j]);
    }

    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(DEC_MASK, m, i));
    }

    if (lane == 0) { s_red[warp] = m; }

    __syncthreads();

    #pragma unroll
    for (int w = 0; w < DEC_WARPS; ++w) {
        m = fmaxf(m, s_red[w]);
    }

    // Everyone has read s_red before anyone reuses it for the sums.
    __syncthreads();

    float sum = 0.0f;

    for (int j = tid; j <= p; j += DEC_THREADS) {
        const float e = expf(s_score[j] - m);
        s_score[j] = e;
        sum += e;
    }

    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        sum += __shfl_xor_sync(DEC_MASK, sum, i);
    }

    if (lane == 0) { s_red[warp] = sum; }

    __syncthreads();

    sum = 0.0f;

    #pragma unroll
    for (int w = 0; w < DEC_WARPS; ++w) {
        sum += s_red[w];
    }

    const float inv_sum = 1.0f / sum;

    // ---- walk 2, values: out = sum_j P[j] v_j. Each thread keeps its 8 columns for its stripe ----
    float acc[8] = {0.0f};

    for (int j = stripe; j <= p; j += DEC_STRIPES) {
        const float pj = s_score[j] * inv_sum;

        const uint4 v = *reinterpret_cast<const uint4*>(kv + j * kv_row + D + (c << 3));
        const unsigned int w[4] = { v.x, v.y, v.z, v.w };

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i]     += pj * __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
            acc[2 * i + 1] += pj * __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_part[stripe][(c << 3) + i] = acc[i];
    }

    __syncthreads();

    // Thread tid < 64 now owns column tid of the head: add the 32 stripes' partial sums for it.
    if (tid < DEC_HEAD) {
        float total = 0.0f;

        #pragma unroll
        for (int s = 0; s < DEC_STRIPES; ++s) {
            total += s_part[s][tid];
        }

        out[static_cast<size_t>(slot) * D + head * DEC_HEAD + tid] = __float2half(total);
    }
}

// qkv [S, 3D], cache [S, Tc, 2D] (one layer), pos [S] -> out [S, D].  Appends row pos[s] to every slot's cache.
cudaError_t attention_decode_launcher(const half* qkv, half* cache, const int* pos, half* out, const int S, const int H, const int Tc, const int D, cudaStream_t stream = 0) {
    if ((S < 1) || (D != H * DEC_HEAD) || (Tc < 1) || (Tc > DEC_MAX_T)) { return cudaErrorInvalidValue; }

    dim3 tpb(DEC_THREADS);
    dim3 bpg(H, S);

    attention_decode<<<bpg, tpb, 0, stream>>>(qkv, cache, pos, out, Tc, D);
    return cudaGetLastError();
}
