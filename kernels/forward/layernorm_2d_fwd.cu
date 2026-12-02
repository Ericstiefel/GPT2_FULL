
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cassert>

// E = d = 1024, N will always be 1024 here. The rows will vary by how many tokens have been produced so far.

// This is a training kernel, otherwise we wouldn't require storing mus and sigmas.
// If we want to work in batches, just multiply num blocks by B.


constexpr unsigned int MASK = 0xffffffff;
constexpr float LN_EPS = 1e-5f; // GPT-2 layernorm epsilon.

// 128 threads * 8 halves = 1024, so each thread owns 8 halves = 16 bytes, loaded as one uint4.
// Little-endian: element 0 is the low 16 bits of .x.
__device__ __forceinline__ void unpack8(const uint4 v, float* f) {
    const unsigned int w[4] = { v.x, v.y, v.z, v.w };
    for (int i = 0; i < 4; ++i) {
        f[2 * i]     = __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
        f[2 * i + 1] = __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
    }
}

__device__ __forceinline__ uint4 pack8(const float* f) {
    unsigned int w[4];
    for (int i = 0; i < 4; ++i) {
        const unsigned int lo = __half_as_ushort(__float2half(f[2 * i]));
        const unsigned int hi = __half_as_ushort(__float2half(f[2 * i + 1]));
        w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void warp_sums(float& v1, float& v2) {
    for (int i = 16; i > 0; i >>= 1) {
        v1 += __shfl_down_sync(MASK, v1, i);
        v2 += __shfl_down_sync(MASK, v2, i);
    }
}

// Each block will do a row.
// Will not do welford update here, will do E[X^2] - E[X]^2, N = 1024, underflow unlikely.
// Stores mu and 1/sigma per row (sigma = sqrt(var + eps)) for the backward pass.
// inp / out / phi / beta must be 16-byte aligned (cudaMalloc guarantees this).
__global__ __launch_bounds__(128) void layerNorm2D_fwd(const half* __restrict__ inp, const half* __restrict__ phi, const half* __restrict__ beta,
    half* __restrict__ out, float* __restrict__ mus, float* __restrict__ r_sigmas, const int N) {
        __shared__ float reg_sums[4];
        __shared__ float sq_sums[4];
        __shared__ float mu;
        __shared__ float r_sigma;

        const int tid = threadIdx.x;
        const int bx = blockIdx.x;

        const int warp = tid >> 5;
        const int lane = tid & 31;

        const size_t row = (size_t)bx * N;
        const int col = tid * 8;

        float x[8], p[8], b[8];
        unpack8(*reinterpret_cast<const uint4*>(inp + row + col), x);
        unpack8(*reinterpret_cast<const uint4*>(phi + col), p);
        unpack8(*reinterpret_cast<const uint4*>(beta + col), b);

        float reg_sum = 0.0f;
        float sq_sum = 0.0f;

        for (int i = 0; i < 8; ++i) {
            reg_sum += x[i];
            sq_sum += x[i] * x[i];
        }
        warp_sums(reg_sum, sq_sum);

        if (lane == 0) {
            reg_sums[warp] = reg_sum;
            sq_sums[warp] = sq_sum;
        }

        __syncthreads();

        if (warp == 0) {
            reg_sum = (lane < 4) ? reg_sums[lane] : 0.0f;
            sq_sum = (lane < 4) ? sq_sums[lane] : 0.0f;

            warp_sums(reg_sum, sq_sum);

            if (lane == 0) {
                const float m = reg_sum / N;
                const float var = fmaxf(sq_sum / N - m * m, 0.0f); // E[X^2] - E[X]^2
                const float rs = rsqrtf(var + LN_EPS);

                mu = m;
                r_sigma = rs;
                mus[bx] = m;
                r_sigmas[bx] = rs;
            }
        }

        __syncthreads();

        const float m = mu;
        const float s = r_sigma;

        float o[8];

        for (int i = 0; i < 8; ++i) {
            o[i] = (x[i] - m) * s * p[i] + b[i];
        }

        *reinterpret_cast<uint4*>(out + row + col) = pack8(o);
    }


void layerNorm2d_fwd_launcher(const half* inp, const half* phis, const half* betas, half* out, float* mus, float* r_sigmas, const int M, const int N, cudaStream_t stream = 0) {
    assert(N == 1024 && "N must be 1024, otherwise the kernel doesn't work");

    dim3 bpg(M);
    dim3 tpb(128);

    layerNorm2D_fwd<<<bpg, tpb, 0, stream>>>(inp, phis, betas, out, mus, r_sigmas, N);
}