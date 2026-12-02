#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Parameter initialisation, on the float master weights:
//
//   init_normal    w[i] = mean + stddev * z_i,  z_i standard normal        (stddev = 0: a constant fill)
//   cast_to_half   w16[i] = half(w[i])          the copy the model reads
//
// The random numbers are counter-based: element i's value is a hash of (seed, i), so the result
// does not depend on the launch shape and there is no generator state to carry around.
// A thread makes one Box-Muller pair = two neighbouring elements:
//     u1 in (0, 1], u2 in [0, 1)  ->  r = sqrt(-2 ln u1),  z0 = r cos(2 pi u2),  z1 = r sin(2 pi u2)
// The hash is the 32-bit finaliser of MurmurHash3 (a fixed sequence of xor-shifts and multiplies).

constexpr int INIT_THREADS = 256;

// n a multiple of 2.
__global__ __launch_bounds__(INIT_THREADS) void init_normal(float* __restrict__ w, const size_t n, const float mean, const float stddev, const unsigned int seed) {
    const size_t pair = static_cast<size_t>(blockIdx.x) * INIT_THREADS + threadIdx.x;

    if ((pair << 1) >= n) { return; }

    unsigned int h1 = (static_cast<unsigned int>(pair) * 2u)      ^ (seed * 0x9E3779B9u);
    unsigned int h2 = (static_cast<unsigned int>(pair) * 2u + 1u) ^ (seed * 0x9E3779B9u);

    h1 ^= h1 >> 16; h1 *= 0x85EBCA6Bu; h1 ^= h1 >> 13; h1 *= 0xC2B2AE35u; h1 ^= h1 >> 16;
    h2 ^= h2 >> 16; h2 *= 0x85EBCA6Bu; h2 ^= h2 >> 13; h2 *= 0xC2B2AE35u; h2 ^= h2 >> 16;

    const float u1 = (static_cast<float>(h1 >> 8) + 1.0f) * (1.0f / 16777216.0f);     // (0, 1]
    const float u2 = static_cast<float>(h2 >> 8) * (1.0f / 16777216.0f);              // [0, 1)

    const float r = sqrtf(-2.0f * logf(u1));

    float sn, cs;
    sincosf(6.283185307179586f * u2, &sn, &cs);

    w[pair << 1]       = mean + stddev * r * cs;
    w[(pair << 1) + 1] = mean + stddev * r * sn;
}

// Both arrays 16-byte aligned, n a multiple of 8. A thread owns 8 neighbouring elements.
__global__ __launch_bounds__(INIT_THREADS) void cast_to_half(const float* __restrict__ w, half* __restrict__ w16, const size_t n) {
    const size_t i0 = (static_cast<size_t>(blockIdx.x) * INIT_THREADS + threadIdx.x) << 3;

    if (i0 >= n) { return; }

    const float4 a = reinterpret_cast<const float4*>(w + i0)[0];
    const float4 b = reinterpret_cast<const float4*>(w + i0)[1];

    // Little-endian: element 0 is the low 16 bits of .x.
    const unsigned int o0 = (unsigned int)__half_as_ushort(__float2half(a.x)) | ((unsigned int)__half_as_ushort(__float2half(a.y)) << 16);
    const unsigned int o1 = (unsigned int)__half_as_ushort(__float2half(a.z)) | ((unsigned int)__half_as_ushort(__float2half(a.w)) << 16);
    const unsigned int o2 = (unsigned int)__half_as_ushort(__float2half(b.x)) | ((unsigned int)__half_as_ushort(__float2half(b.y)) << 16);
    const unsigned int o3 = (unsigned int)__half_as_ushort(__float2half(b.z)) | ((unsigned int)__half_as_ushort(__float2half(b.w)) << 16);

    *reinterpret_cast<uint4*>(w16 + i0) = make_uint4(o0, o1, o2, o3);
}

// w [n] (float) = mean + stddev * normal. Use a different seed for every tensor.
cudaError_t init_normal_launcher(float* w, const size_t n, const float mean, const float stddev, const unsigned int seed, cudaStream_t stream = 0) {
    if ((n % 2 != 0) || (n > 0xffffffffull)) { return cudaErrorInvalidValue; }

    const size_t pairs = n >> 1;

    dim3 tpb(INIT_THREADS);
    dim3 bpg((unsigned int)((pairs + INIT_THREADS - 1) / INIT_THREADS));

    init_normal<<<bpg, tpb, 0, stream>>>(w, n, mean, stddev, seed);
    return cudaGetLastError();
}

// w16 [n] (half) = w [n] (float)
cudaError_t cast_to_half_launcher(const float* w, half* w16, const size_t n, cudaStream_t stream = 0) {
    if (n % 8 != 0) { return cudaErrorInvalidValue; }

    const size_t per_block = static_cast<size_t>(INIT_THREADS) * 8;

    dim3 tpb(INIT_THREADS);
    dim3 bpg((unsigned int)((n + per_block - 1) / per_block));

    cast_to_half<<<bpg, tpb, 0, stream>>>(w, w16, n);
    return cudaGetLastError();
}
