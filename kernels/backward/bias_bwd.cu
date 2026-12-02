#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Bias gradient of a linear layer Y = X W + b:
//
//     db [N] = column sums of dY [M, N]          dY half, db float (a parameter gradient).
//
// N is a runtime value: it only sets how many blocks are launched, so the same kernel serves
// N = D (the two projections), 3D (QKV) and 4D (the MLP up-projection).
//
// A block owns 256 neighbouring columns. Inside it:
//   lane -> 8 columns (one 16-byte load per row), so a warp reads 512 contiguous bytes of a row;
//   warp -> which rows: warp w takes rows w, w + 8, w + 16, ...
// so the 8 warps walk down the rows side by side instead of one thread visiting all M of them.
// (One thread per column walking all M rows was measured at 0.05 ms for M = 1024: the M loads
// of a thread are serial, and each warp instruction only moved 64 bytes.)
// At the end the 8 warps' partial sums meet in shared memory and thread c adds up column c.

constexpr int BIAS_THREADS = 256;                 // 8 warps
constexpr int BIAS_WARPS   = BIAS_THREADS / 32;
constexpr int BIAS_COLS    = 32 * 8;              // columns per block: 32 lanes x 8 halves
static_assert(BIAS_COLS == BIAS_THREADS, "the final step gives every column of the block to one thread");

// dY must be 16-byte aligned (cudaMalloc guarantees this) and N a multiple of 256.
__global__ __launch_bounds__(BIAS_THREADS) void bias_bwd(const half* __restrict__ dY, float* __restrict__ db, const int M, const int N) {
    __shared__ float partial[BIAS_WARPS][BIAS_COLS];

    const int tid = threadIdx.x;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int block_col = blockIdx.x * BIAS_COLS;

    const half* p = dY + block_col + (lane << 3);

    float sum[8] = {0.0f};

    // Little-endian: element 0 is the low 16 bits of .x.
    #pragma unroll 4
    for (int r = warp; r < M; r += BIAS_WARPS) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + static_cast<size_t>(r) * N);

        sum[0] += __half2float(__ushort_as_half((unsigned short)(v.x & 0xffffu)));
        sum[1] += __half2float(__ushort_as_half((unsigned short)(v.x >> 16)));
        sum[2] += __half2float(__ushort_as_half((unsigned short)(v.y & 0xffffu)));
        sum[3] += __half2float(__ushort_as_half((unsigned short)(v.y >> 16)));
        sum[4] += __half2float(__ushort_as_half((unsigned short)(v.z & 0xffffu)));
        sum[5] += __half2float(__ushort_as_half((unsigned short)(v.z >> 16)));
        sum[6] += __half2float(__ushort_as_half((unsigned short)(v.w & 0xffffu)));
        sum[7] += __half2float(__ushort_as_half((unsigned short)(v.w >> 16)));
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        partial[warp][(lane << 3) + i] = sum[i];
    }

    __syncthreads();

    // Thread tid now owns column tid of the block: add the 8 warps' partial sums for it.
    float total = 0.0f;

    #pragma unroll
    for (int w = 0; w < BIAS_WARPS; ++w) {
        total += partial[w][tid];
    }

    db[block_col + tid] = total;
}

// db [N] (float) = column sums of dY [M, N]. Overwrites db.
cudaError_t bias_bwd_launcher(const half* dY, float* db, const int M, const int N, cudaStream_t stream = 0) {
    if (N % BIAS_COLS != 0) { return cudaErrorInvalidValue; }

    dim3 tpb(BIAS_THREADS);
    dim3 bpg(N / BIAS_COLS);

    bias_bwd<<<bpg, tpb, 0, stream>>>(dY, db, M, N);
    return cudaGetLastError();
}
