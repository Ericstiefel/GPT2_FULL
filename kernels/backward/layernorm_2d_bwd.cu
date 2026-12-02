#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cassert>


constexpr unsigned int MASK = 0xffffffff;

__device__ __forceinline__ void warp_sum(float& v1, float& v2) {
    for (int i = 16; i > 0; i >>= 1) {
        v1 += __shfl_down_sync(MASK, v1, i);
        v2 += __shfl_down_sync(MASK, v2, i);

    }
}


// Pulls half number `ele` (0..3) out of 4 consecutive halves loaded as one 64-bit word.
// Little-endian: element 0 is the low 16 bits.
__device__ __forceinline__ float grab_ele(const uint64_t bits, const int ele) {
    return __half2float(__ushort_as_half((unsigned short)(bits >> (ele << 4))));

}

// What happens to the input gradient this kernel produces (template argument).
constexpr int LN_OVERWRITE   = 0;   // out  = dx    the final LayerNorm: the first write into the residual-gradient buffer
constexpr int LN_ACCUMULATE  = 1;   // out += dx    every LayerNorm inside a block. `out` is the residual-gradient buffer,
                                    //              and adding into it IS the backward of the residual add.

// Each thread will do 4 output elements. Only works for N = 1024.
// Activation gradients (grads in, out) are halves, like every tensor the GEMMs read; the
// parameter gradients d_phi / d_beta further down stay float.
// Fill in blocks per SM
template <int MODE>
__global__ __launch_bounds__(256) void layernorm_2d_bwd_inp(const half* __restrict__ inp, const half* __restrict__ grads, const half* __restrict__ phis, const float* __restrict__ mus, const float* __restrict__ r_sigmas, half* __restrict__ out) {
    constexpr int N = 1024;

    __shared__ float sA[8];
    __shared__ float sB[8];
    __shared__ float A;
    __shared__ float B;

    const int tx = threadIdx.x;
    const int bx = blockIdx.x;

    const int warp = tx >> 5;
    const int lane = tx & 31;

    const size_t row = (size_t)bx * N;
    const int col = tx * 4;

    // 4 halves = 8 bytes per thread.
    const uint64_t v = *reinterpret_cast<const uint64_t*>(inp + row + col);
    const uint64_t p = *reinterpret_cast<const uint64_t*>(phis + col);
    const uint64_t g = *reinterpret_cast<const uint64_t*>(grads + row + col);

    const float mu = mus[bx];
    const float rsigma = r_sigmas[bx];

    const float rns = rsigma / N;

    float gp[4];   // grad * phi
    float d[4];    // x - mu

    float a_sum = 0.0f;
    float b_sum = 0.0f;

    for (int i = 0; i < 4; ++i) {
        gp[i] = grab_ele(g, i) * grab_ele(p, i);
        d[i] = grab_ele(v, i) - mu;

        a_sum += gp[i];
        b_sum += gp[i] * d[i];

    }

    warp_sum(a_sum, b_sum);

    if (lane == 0) { sA[warp] = a_sum; sB[warp] = b_sum; }

    __syncthreads();

    if (warp == 0) {
        a_sum = (lane < 8) ? sA[lane] : 0.0f;
        b_sum = (lane < 8) ? sB[lane] : 0.0f;

        warp_sum(a_sum, b_sum);

        if (lane == 0) {
            A = a_sum * rns;
            B = b_sum * rns * rsigma * rsigma;

        }
    }

    __syncthreads();

    const float a = A; const float b = B;


    float o[4];

    o[0] = rsigma * gp[0] - a - d[0] * b;
    o[1] = rsigma * gp[1] - a - d[1] * b;
    o[2] = rsigma * gp[2] - a - d[2] * b;
    o[3] = rsigma * gp[3] - a - d[3] * b;

    // The sum is taken in float and rounded to half once, on the way out.
    if (MODE == LN_ACCUMULATE) {
        const uint64_t prev = *reinterpret_cast<const uint64_t*>(out + row + col);

        o[0] += grab_ele(prev, 0);
        o[1] += grab_ele(prev, 1);
        o[2] += grab_ele(prev, 2);
        o[3] += grab_ele(prev, 3);
    }

    // 4 halves back into one 64-bit word, element 0 in the low 16 bits.
    const uint64_t packed = (uint64_t)__half_as_ushort(__float2half(o[0]))
                          | ((uint64_t)__half_as_ushort(__float2half(o[1])) << 16)
                          | ((uint64_t)__half_as_ushort(__float2half(o[2])) << 32)
                          | ((uint64_t)__half_as_ushort(__float2half(o[3])) << 48);

    *reinterpret_cast<uint64_t*>(out + row + col) = packed;


}





// out = dx. For the final LayerNorm, whose output starts the residual-gradient buffer.
void layernorm2d_bwd_inp_launcher(const half* inp, const half* grad, const half* phis, const float* row_mus, const float* row_r_sigmas, half* out, const int M, const int N, cudaStream_t stream = 0) {
    assert(N == 1024 && "This is only for GPT2 N = 1024.");

    dim3 tpb(256);
    dim3 bpg(M);


    layernorm_2d_bwd_inp<LN_OVERWRITE><<<bpg, tpb, 0, stream>>>(inp, grad, phis, row_mus, row_r_sigmas, out);



}

// out += dx. For every LayerNorm inside a block: `out` is the residual-gradient buffer.
void layernorm2d_bwd_inp_accum_launcher(const half* inp, const half* grad, const half* phis, const float* row_mus, const float* row_r_sigmas, half* out, const int M, const int N, cudaStream_t stream = 0) {
    assert(N == 1024 && "This is only for GPT2 N = 1024.");

    dim3 tpb(256);
    dim3 bpg(M);


    layernorm_2d_bwd_inp<LN_ACCUMULATE><<<bpg, tpb, 0, stream>>>(inp, grad, phis, row_mus, row_r_sigmas, out);



}


// Require initial inp, grads, mus and r_sigmas (1/sigma, as stored by the forward kernel). Built for N = 1024, GPT2 medium sizing. This will only use 1 block, overlap with others, as nothing relies on this.
// d_phi and d_beta are of size N. This kernel isn't efficient, and it's not very necessary given it doesn't do much work.
__global__ __launch_bounds__(1024) void layernorm_2d_bwd_phi_beta(const half* __restrict__ ln_inp, const half* __restrict__ grads, const float* __restrict__ mus, const float* __restrict__ r_sigmas, float* __restrict__ d_phi, float* __restrict__ d_beta, const int M) {
    constexpr int N = 1024;

    const int lid = threadIdx.x;

    float phi_sum = 0.0f;
    float beta_sum = 0.0f;

    for (int r = 0; r < M; ++r) {
        const size_t idx = (size_t)r * N + lid;

        float g = __half2float(grads[idx]);
        float x = __half2float(ln_inp[idx]);

        // Whole row loads one.
        float mu = mus[r];
        float rsigma = r_sigmas[r];

        beta_sum += g;
        phi_sum += g * (x - mu) * rsigma;
        
    }

    d_phi[lid] = phi_sum;
    d_beta[lid] = beta_sum;

}

void layernorm_2d_bwd_phi_beta_launcher(const half* ln_inp, const half* grads, const float* mus, const float* r_sigmas, float* d_phi, float* d_beta, const int M, const int N, cudaStream_t stream = 0) {
    assert(N == 1024 && "N must be 1024, GPT2-Med");

    layernorm_2d_bwd_phi_beta<<<1, 1024, 0, stream>>>(ln_inp, grads, mus, r_sigmas, d_phi, d_beta, M);
    
}