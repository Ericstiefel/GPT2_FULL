#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

// The optimiser step, two kernels over the flat parameter arrays:
//
//   grad_sumsq    sum of g^2 over every parameter gradient -> one double (for the gradient norm)
//   adamw_step    AdamW on the float master weights, then the half copy the model reads
//
// Every parameter lives in five parallel arrays of the same length and order:
//     w    float   master weights (the optimiser's truth: an update of lr * something is far
//                  smaller than a half can resolve next to the weight itself)
//     w16  half    the rounded copy the forward and backward kernels read
//     g    float   gradient, still multiplied by the loss scale
//     m    float   first moment
//     v    float   second moment
//
// adamw_step, per element, with gc = g * inv_scale * clip:
//     m  = beta1 m + (1 - beta1) gc
//     v  = beta2 v + (1 - beta2) gc^2
//     w -= lr * ( (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)  +  wd * w )
//     w16 = half(w)
// (decoupled weight decay, the PyTorch AdamW form). The host passes the two bias corrections
// as inv_bc1 = 1 / (1 - beta1^t), inv_bc2 = 1 / (1 - beta2^t).
//
// The clip factor is worked out inside the kernel from the sum of squares, which is still
// sitting in device memory, so the host never has to wait for it:
//     norm = sqrt(sumsq) * inv_scale            (the norm of the UNscaled gradient)
//     clip = max_norm / norm  if norm > max_norm, else 1          (max_norm <= 0: no clipping)
// If the norm is inf or NaN (a half overflowed somewhere in the backward) the step is skipped:
// nothing is written.

constexpr int OPT_THREADS = 256;
constexpr int OPT_WARPS   = OPT_THREADS / 32;
constexpr unsigned int OPT_MASK = 0xffffffff;

// How many 16-byte chunks (4 floats) one thread of grad_sumsq adds up before the block reduces.
constexpr int SUMSQ_CHUNKS_PER_THREAD = 64;

// g must be 16-byte aligned, n a multiple of 4. ADDS to *out: zero it before the launch.
__global__ __launch_bounds__(OPT_THREADS) void grad_sumsq(const float* __restrict__ g, double* __restrict__ out, const size_t n) {
    __shared__ float partial[OPT_WARPS];

    const int tid = threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t chunks = n >> 2;
    const size_t stride = static_cast<size_t>(gridDim.x) * OPT_THREADS;

    // Grid-stride: on every trip a warp reads 512 contiguous bytes.
    float s = 0.0f;

    for (size_t c = static_cast<size_t>(blockIdx.x) * OPT_THREADS + tid; c < chunks; c += stride) {
        const float4 v = *reinterpret_cast<const float4*>(g + (c << 2));
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        s += __shfl_down_sync(OPT_MASK, s, i);
    }

    if (lane == 0) { partial[warp] = s; }

    __syncthreads();

    if (tid == 0) {
        double total = 0.0;

        #pragma unroll
        for (int w = 0; w < OPT_WARPS; ++w) {
            total += static_cast<double>(partial[w]);
        }

        atomicAdd(out, total);
    }
}

// All arrays 16-byte aligned, n a multiple of 8. A thread owns 8 neighbouring parameters:
// two float4 of each float array and one 16-byte chunk of the half copy.
__global__ __launch_bounds__(OPT_THREADS) void adamw_step(float* __restrict__ w, half* __restrict__ w16, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
    const double* __restrict__ sumsq, const size_t n,
    const float lr, const float beta1, const float beta2, const float eps, const float wd,
    const float inv_bc1, const float inv_bc2, const float inv_scale, const float max_norm) {
    const size_t i0 = (static_cast<size_t>(blockIdx.x) * OPT_THREADS + threadIdx.x) << 3;

    if (i0 >= n) { return; }

    const float norm = static_cast<float>(sqrt(*sumsq)) * inv_scale;

    if (!(norm < CUDART_INF_F)) { return; }     // inf or NaN: skip the step

    const float g_mul = inv_scale * (((max_norm > 0.0f) && (norm > max_norm)) ? max_norm / norm : 1.0f);

    float fw[8], fg[8], fm[8], fv[8];

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 a = reinterpret_cast<const float4*>(w + i0)[h];
        const float4 b = reinterpret_cast<const float4*>(g + i0)[h];
        const float4 c = reinterpret_cast<const float4*>(m + i0)[h];
        const float4 d = reinterpret_cast<const float4*>(v + i0)[h];

        fw[4 * h] = a.x; fw[4 * h + 1] = a.y; fw[4 * h + 2] = a.z; fw[4 * h + 3] = a.w;
        fg[4 * h] = b.x; fg[4 * h + 1] = b.y; fg[4 * h + 2] = b.z; fg[4 * h + 3] = b.w;
        fm[4 * h] = c.x; fm[4 * h + 1] = c.y; fm[4 * h + 2] = c.z; fm[4 * h + 3] = c.w;
        fv[4 * h] = d.x; fv[4 * h + 1] = d.y; fv[4 * h + 2] = d.z; fv[4 * h + 3] = d.w;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gc = fg[i] * g_mul;

        fm[i] = beta1 * fm[i] + (1.0f - beta1) * gc;
        fv[i] = beta2 * fv[i] + (1.0f - beta2) * gc * gc;

        const float m_hat = fm[i] * inv_bc1;
        const float v_hat = fv[i] * inv_bc2;

        fw[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * fw[i]);
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        reinterpret_cast<float4*>(w + i0)[h] = make_float4(fw[4 * h], fw[4 * h + 1], fw[4 * h + 2], fw[4 * h + 3]);
        reinterpret_cast<float4*>(m + i0)[h] = make_float4(fm[4 * h], fm[4 * h + 1], fm[4 * h + 2], fm[4 * h + 3]);
        reinterpret_cast<float4*>(v + i0)[h] = make_float4(fv[4 * h], fv[4 * h + 1], fv[4 * h + 2], fv[4 * h + 3]);
    }

    // Little-endian: element 0 is the low 16 bits of .x.
    unsigned int o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i] = (unsigned int)__half_as_ushort(__float2half(fw[2 * i])) | ((unsigned int)__half_as_ushort(__float2half(fw[2 * i + 1])) << 16);
    }

    *reinterpret_cast<uint4*>(w16 + i0) = make_uint4(o[0], o[1], o[2], o[3]);
}

// *out (double, device) += sum of g[i]^2. The caller zeroes *out first (cudaMemsetAsync on the same stream).
cudaError_t grad_sumsq_launcher(const float* g, double* out, const size_t n, cudaStream_t stream = 0) {
    if (n % 4 != 0) { return cudaErrorInvalidValue; }

    const size_t per_block = static_cast<size_t>(OPT_THREADS) * SUMSQ_CHUNKS_PER_THREAD * 4;

    dim3 tpb(OPT_THREADS);
    dim3 bpg((unsigned int)((n + per_block - 1) / per_block));

    grad_sumsq<<<bpg, tpb, 0, stream>>>(g, out, n);
    return cudaGetLastError();
}

// One AdamW step on n parameters. sumsq must cover the WHOLE model's gradient, not just these n.
cudaError_t adamw_step_launcher(float* w, half* w16, const float* g, float* m, float* v, const double* sumsq, const size_t n,
    const float lr, const float beta1, const float beta2, const float eps, const float wd,
    const float inv_bc1, const float inv_bc2, const float inv_scale, const float max_norm, cudaStream_t stream = 0) {
    if (n % 8 != 0) { return cudaErrorInvalidValue; }

    const size_t per_block = static_cast<size_t>(OPT_THREADS) * 8;

    dim3 tpb(OPT_THREADS);
    dim3 bpg((unsigned int)((n + per_block - 1) / per_block));

    adamw_step<<<bpg, tpb, 0, stream>>>(w, w16, g, m, v, sumsq, n, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, inv_scale, max_norm);
    return cudaGetLastError();
}
