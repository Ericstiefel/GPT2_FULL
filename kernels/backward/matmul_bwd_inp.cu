#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

/*
Input gradient of a linear layer Y = X W + b:

    dX [M, N] = dY [M, K] * W^T          W is stored [N, K] = [in, out], exactly as the forward uses it.

This is forward/matmul.cu with the B operand transposed. What changed, and what did not:
  - same:    A side (dY is [M, K], row-major along k, like the forward's A), pipeline, mma loop,
             block -> tile mapping, half epilogue through the parking area.
  - changed: the B tile. B[k][n] = W[n][k], and a row of W runs along k (the reduction dim), so
             a k-tile of W is 128 rows (n) of 32 halves (k): the same shape as the A tile.
             It is copied like the A tile, swizzled like the A tile, and read with a plain
             (non-trans) ldmatrix, the same way attention.cu reads K for Q K^T.
  - added:   an optional tail that multiplies the output by a saved gelu'(z) tile.
*/

 constexpr int BM = 128;
 constexpr int BK = 32;
 constexpr int BN = 128;


 constexpr int G = 8;

 constexpr int THREADS = 256;   // 8 warps, each owns a 64 x 32 piece of the 128 x 128 output tile
 constexpr int STAGES  = 3;     // smem pipeline depth: tiles t .. t+STAGES-1 are in smem / in flight at once
 static_assert(STAGES >= 2, "the pipeline needs one stage to read and one to fill");

 // Both tiles are 128 rows of BK = 32 halves. Each thread copies whole 16-byte chunks.
 constexpr int COPIES = (BM * BK / 8) / THREADS;   // cp.async per thread per tile (2), for A and for B
 constexpr int COPY_ROWS = (THREADS * 8) / BK;     // rows of a tile covered by one pass of all threads (64)
 static_assert((BM * BK / 8) % THREADS == 0, "tile must split evenly over the threads");
 static_assert((THREADS * 8) % BK == 0, "a pass of all threads must cover whole rows");
 // The hoisted addresses rely on the swizzle being the same for rows that are these far apart.
 static_assert(COPY_ROWS % 8 == 0, "copy passes must not change the swizzle");
 static_assert(BM == 128 && BN == 128 && BK == 32, "warp layout below is written for 128 x 128 x 32");


// ---------------------------------------------------------------------------------------
// PTX wrappers (same as forward/matmul.cu)
// ---------------------------------------------------------------------------------------

// 16-byte async copy global -> shared.
__device__ __forceinline__ void cp_async_128(const uint32_t smem_addr, const half* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Four 8x8 matrices. Lanes 8j..8j+7 supply the 8 row addresses of matrix j, which lands in r[j].
// Each thread gets ROW lane>>2, elements (lane&3)*2, +1 of every matrix.
__device__ __forceinline__ void ld_matrix_x4(uint32_t* r, const uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
}

// c[0..3] += A(16x16) * B(16x8). Pass a reference to the first of the 4 accumulator floats.
__device__ __forceinline__ void mma(const uint32_t* a, const uint32_t* b, float& c0) {
    float* c = &c0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// XOR-swizzle on 16-byte chunks (8 halves) for rows of BK = 32 halves (4 chunks), used by BOTH
// tiles here. Rows alternate between the two bank halves, and the xor has to stay inside the
// 4 chunks, so xor with (r >> 1) & 3. c must be a multiple of 8.
__device__ __forceinline__ uint32_t swizzle(half* smem_ptr, const int r, const int c) {
    half* p = smem_ptr + r * BK + (((c >> 3) ^ ((r >> 1) & 3)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// What the epilogue does to the output tile while it is still in registers (template argument).
constexpr int EPI_NONE  = 0;   // dX = dY W^T
constexpr int EPI_DGELU = 1;   // dX = (dY W^T) * dgelu        backward of the MLP projection: writes dZ directly

// Blocks per SM on the RTX A4500 (sm_86): 2, same limits as the forward GEMM.
//
//   dY    [M, K]   gradient arriving at the layer's output.
//   W     [N, K]   the layer's weight, [in, out].
//   dX    [M, N]   gradient for the layer's input. Overwritten.
//   dgelu [M, N]   read when EPI == EPI_DGELU, otherwise unused (pass nullptr). The gelu'(z)
//                  buffer the forward GEMM + bias + GELU wrote.
template <int EPI>
__global__ __launch_bounds__(THREADS, 2) void GEMM_bwd_inp(const half* __restrict__ dY, const half* __restrict__ W, half* __restrict__ dX,
    const half* __restrict__ dgelu, const int M, const int K, const int N) {
    /*
    STAGES * 2 * ((BM * BK) + (BN * BK)) = 49,152 bytes = exactly the 48 KB static limit.
    */
    __shared__ alignas(16) half smem[STAGES * (BM * BK + BN * BK)];
    half* const sA = smem;                       // [STAGES][BM][BK]   dY tile: rows m, 32 halves along k
    half* const sB = smem + STAGES * BM * BK;    // [STAGES][BN][BK]   W tile:  rows n, 32 halves along k

    constexpr uint32_t A_STAGE_BYTES = sizeof(half) * BM * BK;
    constexpr uint32_t B_STAGE_BYTES = sizeof(half) * BN * BK;

    float rC[4][4][4] = {0.0f};

    const int tx = threadIdx.x;
    // Tile swizzle: the grid is 1D, and the linear block id is mapped to an output tile.
    // Every (tile_m, tile_n) is still produced by exactly one block.
    const int tiles_m = M / BM;
    const int tiles_n = N / BN;

    const int id = blockIdx.x;
    const int band = id / (G * tiles_m);
    const int first_n = band * G;
    const int g = min(tiles_n - first_n, G);
    const int in_band = id % (G * tiles_m);

    const int by = in_band / g;
    const int bx = in_band % g;

    const int begin_a_row = BM * by;
    const int begin_b_col = BN * (first_n + bx);

    const int warp = tx >> 5;
    const int lane = tx & 31;

    const int warp_row_off = 64 * (warp / 4);
    const int warp_col_off = 32 * (warp & 3);

    // -----------------------------------------------------------------------------------
    // Everything that does not change from one k-tile to the next is computed ONCE, here.
    // -----------------------------------------------------------------------------------

    // Copy side. Both tiles have the same shape, so one (row, col) serves both: thread tx owns
    // chunk tx of each pass, and pass p is COPY_ROWS rows further down (same swizzle).
    const int copy_row = (tx << 3) / BK;
    const int copy_col = (tx << 3) & (BK - 1);

    const uint32_t a_copy_dst = swizzle(sA, copy_row, copy_col);
    const uint32_t b_copy_dst = swizzle(sB, copy_row, copy_col);

    // Global sources for k-tile 0. Both operands have rows of K halves running along k, so both
    // step COPY_ROWS rows per pass and BK halves to the right per k-tile.
    //   dY row = output row m,   W row = output column n.
    const half* a_src = dY + static_cast<size_t>(begin_a_row + copy_row) * K + copy_col;
    const half* b_src = W  + static_cast<size_t>(begin_b_col + copy_row) * K + copy_col;
    const size_t pass_step = static_cast<size_t>(COPY_ROWS) * K;

    // ldmatrix side, addresses in stage 0.
    // A (x4): lanes 0-15 give rows 0-15, lanes 16-31 the same rows 8 columns to the right.
    //   Stepping 16 rows (m_dim) leaves the swizzle alone  -> constant offset.
    //   Stepping 16 columns (k_dim) goes through the xor   -> one address per k_dim.
    // B (x4, NOT trans): the mma B fragment wants, per thread, column n = lane>>2 and rows
    //   k = (lane&3)*2, +1. The tile is stored [n][k], so that is ROW lane>>2 of an 8x8 whose
    //   rows are n: a plain load. The four matrices of one load are
    //       [0] n 0-7,  k 0-7     [1] n 0-7,  k 8-15      -> B fragment of the even n_dim
    //       [2] n 8-15, k 0-7     [3] n 8-15, k 8-15      -> B fragment of the odd n_dim
    //   so lanes 8j..8j+7 point at rows (lane&7) + 8*(j>>1), column 8*(j&1).
    //   Stepping 16 rows (n pair) leaves the swizzle alone -> constant offset.
    //   Stepping 16 columns (k_dim) goes through the xor   -> one address per k_dim.
    const int a_ld_row = warp_row_off + (lane & 15);
    const int a_ld_col = (lane >> 4) << 3;
    const int b_ld_row = warp_col_off + (lane & 7) + ((lane >> 4) << 3);
    const int b_ld_col = ((lane >> 3) & 1) << 3;

    const uint32_t a_ld[2] = { swizzle(sA, a_ld_row, a_ld_col),
                               swizzle(sA, a_ld_row, a_ld_col + 16) };
    const uint32_t b_ld[2] = { swizzle(sB, b_ld_row, b_ld_col),
                               swizzle(sB, b_ld_row, b_ld_col + 16) };

    // -----------------------------------------------------------------------------------
    // Pipeline, identical to the forward GEMM. Tile t lives in stage t % STAGES.
    // -----------------------------------------------------------------------------------
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s * BK < K) {
            // Issue the copies of k-tile s into stage s, then move the source pointers on one tile.
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(a_copy_dst + s * A_STAGE_BYTES + p * (COPY_ROWS * BK * sizeof(half)), a_src + p * pass_step);
            }
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(b_copy_dst + s * B_STAGE_BYTES + p * (COPY_ROWS * BK * sizeof(half)), b_src + p * pass_step);
            }
            a_src += BK;
            b_src += BK;
        }
        commit_group();
    }

    int read = 0;             // stage holding the tile being multiplied
    int write = STAGES - 1;   // stage the next request goes to (the one read from in the previous iteration)

    // Counting the tiles down is deliberate (see forward/matmul.cu).
    for (int tiles_left = K / BK; tiles_left > 0; --tiles_left) {
        wait_group<STAGES - 2>();
        // One barrier does both jobs: tile t is visible to every warp, and every warp is done
        // reading stage `write` (tile t-1), so it can be overwritten.
        __syncthreads();

        if (tiles_left > STAGES - 1) {
            // Issue the copies of the next k-tile into stage `write`, then move the source pointers on.
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(a_copy_dst + write * A_STAGE_BYTES + p * (COPY_ROWS * BK * sizeof(half)), a_src + p * pass_step);
            }
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(b_copy_dst + write * B_STAGE_BYTES + p * (COPY_ROWS * BK * sizeof(half)), b_src + p * pass_step);
            }
            a_src += BK;
            b_src += BK;
        }
        commit_group();

        const uint32_t a_stage = read * A_STAGE_BYTES;
        const uint32_t b_stage = read * B_STAGE_BYTES;

        // MMA TILE
        // Per k_dim: 4 A loads + 2 B loads feed all 16 mma, as in the forward.
        #pragma unroll
        for (int k_dim = 0; k_dim < 2; ++k_dim) {
            uint32_t rA[4][4];
            uint32_t rB[2][4];

            #pragma unroll
            for (int m_dim = 0; m_dim < 4; ++m_dim) {
                ld_matrix_x4(rA[m_dim], a_ld[k_dim] + a_stage + m_dim * (16 * BK * sizeof(half)));
            }
            #pragma unroll
            for (int n_pair = 0; n_pair < 2; ++n_pair) {
                ld_matrix_x4(rB[n_pair], b_ld[k_dim] + b_stage + n_pair * (16 * BK * sizeof(half)));
            }

            #pragma unroll
            for (int m_dim = 0; m_dim < 4; ++m_dim) {
                #pragma unroll
                for (int n_dim = 0; n_dim < 4; ++n_dim) {
                    mma(rA[m_dim], &rB[n_dim >> 1][(n_dim & 1) << 1], rC[m_dim][n_dim][0]);
                }
            }
        }

        write = read;
        read = (read + 1 == STAGES) ? 0 : read + 1;
    }



    // -----------------------------------------------------------------------------------
    // Epilogue: each warp parks its 64 x 32 piece in shared memory and writes it out as whole
    // 16-byte chunks, as in the forward GEMM.
    // -----------------------------------------------------------------------------------
    static_assert(THREADS / 32 * (BM / 2) * (BN / 4) <= STAGES * (BM * BK + BN * BK), "parking area must fit in smem");
    static_assert(BN / 4 == BK, "parking rows reuse the tile row shape");

    // Slower warps may still be reading the last k-tile out of smem.
    __syncthreads();

    half* const park = smem + warp * ((BM / 2) * (BN / 4));
    const int frag_row = lane >> 2;                 // + 8 for the second pair, + 16 per m
    const int frag_col = (lane & 3) << 1;           // + 8 per n
    const int swz = (frag_row >> 1) & 3;            // rows 8 apart share the swizzle

    // Lane -> (row lane>>2, chunk lane&3): one instruction moves 8 full rows of the warp's piece.
    const int out_chunk = lane & 3;
    const size_t out_off = static_cast<size_t>(begin_a_row + warp_row_off + frag_row) * N
                         + (begin_b_col + warp_col_off + (out_chunk << 3));
    half* const park_io = park + frag_row * BK + ((out_chunk ^ swz) << 3);
    const size_t row8 = static_cast<size_t>(8) * N;

    // ---- tail: multiply by gelu'(z) ----
    // The parking area is used in the other direction first: the warp's 64 x 32 piece of dgelu
    // comes in as whole 16-byte chunks (the same chunks the output leaves in), and every thread
    // then picks its own fragment elements out of it.
    if (EPI == EPI_DGELU) {
        #pragma unroll
        for (int p = 0; p < BM / 2 / 8; ++p) {
            *reinterpret_cast<uint4*>(park_io + p * (8 * BK)) = *reinterpret_cast<const uint4*>(dgelu + out_off + p * row8);
        }

        __syncwarp();

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const half* p = park + (frag_row + (m << 4)) * BK + ((n ^ swz) << 3) + frag_col;

                const float2 d0 = __half22float2(*reinterpret_cast<const half2*>(p));
                const float2 d1 = __half22float2(*reinterpret_cast<const half2*>(p + 8 * BK));

                rC[m][n][0] *= d0.x; rC[m][n][1] *= d0.y;
                rC[m][n][2] *= d1.x; rC[m][n][3] *= d1.y;
            }
        }

        // The parking area is reused for the output: every lane must be done reading it.
        __syncwarp();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            half* p = park + (frag_row + (m << 4)) * BK + ((n ^ swz) << 3) + frag_col;

            *reinterpret_cast<half2*>(p)          = __floats2half2_rn(rC[m][n][0], rC[m][n][1]);
            *reinterpret_cast<half2*>(p + 8 * BK) = __floats2half2_rn(rC[m][n][2], rC[m][n][3]);
        }
    }

    // Only this warp touches its parking area, so a warp-level sync is enough.
    __syncwarp();

    #pragma unroll
    for (int p = 0; p < BM / 2 / 8; ++p) {
        *reinterpret_cast<uint4*>(dX + out_off + p * row8) = *reinterpret_cast<const uint4*>(park_io + p * (8 * BK));
    }
}

// dX [M, N] = dY [M, K] * W^T,  W [N, K]
cudaError_t gemm_bwd_inp_launcher(const half* dY, const half* W, half* dX, const int M, const int K, const int N, cudaStream_t stream = 0) {
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));   // 1D: the kernel maps the block id to a tile

    GEMM_bwd_inp<EPI_NONE><<<bpg, tpb, 0, stream>>>(dY, W, dX, nullptr, M, K, N);
    return cudaGetLastError();
}

// dX [M, N] = (dY [M, K] * W^T) * dgelu [M, N],  W [N, K]
cudaError_t gemm_bwd_inp_dgelu_launcher(const half* dY, const half* W, const half* dgelu, half* dX, const int M, const int K, const int N, cudaStream_t stream = 0) {
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));

    GEMM_bwd_inp<EPI_DGELU><<<bpg, tpb, 0, stream>>>(dY, W, dX, dgelu, M, K, N);
    return cudaGetLastError();
}

// Every CUDA runtime call returns a cudaError_t. Wrap them so a failure is reported where it happens.
#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        cudaError_t err_ = (call);                                                              \
        if (err_ != cudaSuccess) {                                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)


int main() {
    // The profiler starts out capturing. Switch it off straight away so only the final run is recorded.
    CUDA_CHECK(cudaFree(nullptr));
    CUDA_CHECK(cudaProfilerStop());

    // GPT-2 small, backward of the MLP projection (step M4): dG = dR * W2^T, then * gelu' -> dZ
    //   dR [N_tok, D],  W2 [F, D],  dG / dZ [N_tok, F].
    // Same three sizes as the test in forward/matmul.cu, so the timings compare directly.
    const int M = 1024;   // tokens = B * T
    const int K = 768;    // D   (the layer's output width: the reduction dim here)
    const int N = 3072;   // F   (the layer's input width)

    {
        int dev = 0, blocks_per_sm = 0;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, GEMM_bwd_inp<EPI_NONE>, THREADS, 0));
        const int grid = (M / BM) * (N / BN);
        const int wave = blocks_per_sm * prop.multiProcessorCount;
        printf("occupancy: %d blocks/SM x %d SMs = %d blocks per wave; grid = %d blocks = %.2f waves\n",
               blocks_per_sm, prop.multiProcessorCount, wave, grid, (double)grid / wave);
    }

    const size_t bytes_dY = sizeof(half) * M * K;
    const size_t bytes_W  = sizeof(half) * N * K;
    const size_t bytes_dX = sizeof(half) * M * N;

    half *h_dY, *h_W, *h_dg, *h_dX;
    CUDA_CHECK(cudaMallocHost(&h_dY, bytes_dY));
    CUDA_CHECK(cudaMallocHost(&h_W,  bytes_W));
    CUDA_CHECK(cudaMallocHost(&h_dg, bytes_dX));
    CUDA_CHECK(cudaMallocHost(&h_dX, bytes_dX));

    // Values in [-1, 1) from a small LCG; W scaled down so the sums stay O(1). gelu' lives in about [-0.13, 1.13].
    uint32_t seed = 4242u;
    for (int i = 0; i < M * K; ++i) { seed = seed * 1664525u + 1013904223u; h_dY[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }
    for (int i = 0; i < N * K; ++i) { seed = seed * 1664525u + 1013904223u; h_W[i]  = __float2half(((float)(seed >> 8) / 8388608.0f - 1.0f) * 0.125f); }
    for (int i = 0; i < M * N; ++i) { seed = seed * 1664525u + 1013904223u; h_dg[i] = __float2half((float)(seed >> 8) / 16777216.0f * 1.26f - 0.13f); }

    half *d_dY, *d_W, *d_dg, *d_dX;
    CUDA_CHECK(cudaMalloc(&d_dY, bytes_dY));
    CUDA_CHECK(cudaMalloc(&d_W,  bytes_W));
    CUDA_CHECK(cudaMalloc(&d_dg, bytes_dX));
    CUDA_CHECK(cudaMalloc(&d_dX, bytes_dX));

    CUDA_CHECK(cudaMemcpy(d_dY, h_dY, bytes_dY, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W,  h_W,  bytes_W,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dg, h_dg, bytes_dX, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up (untimed): first launches pay for module load, clock ramp-up, etc.
    const int WARMUP = 50;
    for (int i = 0; i < WARMUP; ++i) {
        CUDA_CHECK(gemm_bwd_inp_launcher(d_dY, d_W, d_dX, M, K, N));
    }

    const int RUNS = 50;
    float total_ms = 0.0f;

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(gemm_bwd_inp_launcher(d_dY, d_W, d_dX, M, K, N)); }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    printf("dX = dY W^T            %d x %d x %d: %.4f ms per run (%d runs), %.1f GFLOP/s\n", M, K, N, total_ms / RUNS, RUNS, 2.0 * M * K * N / (total_ms / RUNS * 1e6));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(gemm_bwd_inp_dgelu_launcher(d_dY, d_W, d_dg, d_dX, M, K, N)); }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    printf("dX = (dY W^T) * gelu'  %d x %d x %d: %.4f ms per run (%d runs)\n", M, K, N, total_ms / RUNS, RUNS);

    // Final run: the only one the profiler sees.
    CUDA_CHECK(cudaProfilerStart());
    CUDA_CHECK(gemm_bwd_inp_launcher(d_dY, d_W, d_dX, M, K, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    // Check both variants against a CPU dot product in double precision. The sample walks over
    // every warp piece and fragment position of the tile (131 and 977 are odd, so rows and
    // columns cycle through all residues mod 128).
    const int CHECKS = 2048;
    int bad = 0;

    CUDA_CHECK(cudaMemcpy(h_dX, d_dX, bytes_dX, cudaMemcpyDeviceToHost));
    int bad_plain = 0;
    for (int t = 0; t < CHECKS; ++t) {
        const int r = (t * 131 + 7) % M;
        const int c = (t * 977 + 13) % N;
        double ref = 0.0;
        for (int k = 0; k < K; ++k) { ref += (double)__half2float(h_dY[r * K + k]) * (double)__half2float(h_W[(size_t)c * K + k]); }
        const double got = (double)__half2float(h_dX[(size_t)r * N + c]);
        if (!(fabs(got - ref) <= 1e-2 * fabs(ref) + 2e-3)) {
            if (bad_plain < 8) { printf("MISMATCH dX[%d][%d]: got %f, expected %f\n", r, c, got, ref); }
            ++bad_plain;
        }
    }
    printf("dX = dY W^T:           %d / %d entries OK\n", CHECKS - bad_plain, CHECKS);

    CUDA_CHECK(gemm_bwd_inp_dgelu_launcher(d_dY, d_W, d_dg, d_dX, M, K, N));
    CUDA_CHECK(cudaMemcpy(h_dX, d_dX, bytes_dX, cudaMemcpyDeviceToHost));
    int bad_dgelu = 0;
    for (int t = 0; t < CHECKS; ++t) {
        const int r = (t * 131 + 7) % M;
        const int c = (t * 977 + 13) % N;
        double ref = 0.0;
        for (int k = 0; k < K; ++k) { ref += (double)__half2float(h_dY[r * K + k]) * (double)__half2float(h_W[(size_t)c * K + k]); }
        ref *= (double)__half2float(h_dg[(size_t)r * N + c]);
        const double got = (double)__half2float(h_dX[(size_t)r * N + c]);
        if (!(fabs(got - ref) <= 1e-2 * fabs(ref) + 2e-3)) {
            if (bad_dgelu < 8) { printf("MISMATCH dgelu dX[%d][%d]: got %f, expected %f\n", r, c, got, ref); }
            ++bad_dgelu;
        }
    }
    printf("dX = (dY W^T) * gelu': %d / %d entries OK\n", CHECKS - bad_dgelu, CHECKS);
    bad = bad_plain + bad_dgelu;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFreeHost(h_dY));
    CUDA_CHECK(cudaFreeHost(h_W));
    CUDA_CHECK(cudaFreeHost(h_dg));
    CUDA_CHECK(cudaFreeHost(h_dX));
    CUDA_CHECK(cudaFree(d_dY));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_dg));
    CUDA_CHECK(cudaFree(d_dX));

    return bad == 0 ? 0 : 1;
}
