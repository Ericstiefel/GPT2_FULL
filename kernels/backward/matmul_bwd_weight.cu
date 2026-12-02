#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

/*
Weight gradient of a linear layer Y = X W + b:

    dW [M, N] = X^T * dY          X [K, M] = [tokens, in],  dY [K, N] = [tokens, out],  dW float.

This is forward/matmul.cu with the A operand transposed. What changed, and what did not:
  - same:    B side (dY is [K, N], like the forward's B), pipeline, mma loop, block -> tile mapping.
  - changed: the A tile. A[m][k] = X[k][m], and a row of X runs along m (the output-row dim), so
             a k-tile of X is 32 rows (k) of 128 halves (m): the same shape as the B tile.
             It is copied like the B tile, swizzled like the B tile, and read with ldmatrix.trans.
  - changed: the epilogue. The output is float (weight gradients are kept in fp32), and a row of
             an mma output fragment is 8 floats = 32 bytes = exactly one sector, so the registers
             are written straight out. No parking area.

The reduction runs over the tokens here, so K is the big dimension: few output tiles, long k loop.
*/

 constexpr int BM = 128;
 constexpr int BK = 32;
 constexpr int BN = 128;


 constexpr int G = 8;

 constexpr int THREADS = 256;   // 8 warps, each owns a 64 x 32 piece of the 128 x 128 output tile
 constexpr int STAGES  = 3;     // smem pipeline depth: tiles t .. t+STAGES-1 are in smem / in flight at once
 static_assert(STAGES >= 2, "the pipeline needs one stage to read and one to fill");

 // Both tiles are BK = 32 rows of 128 halves. Each thread copies whole 16-byte chunks.
 constexpr int COPIES = (BK * BN / 8) / THREADS;   // cp.async per thread per tile (2), for A and for B
 constexpr int COPY_ROWS = (THREADS * 8) / BN;     // rows of a tile covered by one pass of all threads (16)
 static_assert((BK * BN / 8) % THREADS == 0, "tile must split evenly over the threads");
 static_assert((THREADS * 8) % BN == 0, "a pass of all threads must cover whole rows");
 // The hoisted addresses rely on the swizzle being the same for rows that are these far apart.
 static_assert(COPY_ROWS % 8 == 0, "copy passes must not change the swizzle");
 static_assert(BM == 128 && BN == 128 && BK == 32, "warp layout below is written for 128 x 128 x 32");
 static_assert(BM == BN, "the A tile reuses the B tile's row shape");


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

// Four 8x8 matrices, transposed. Lanes 8j..8j+7 supply the 8 row addresses of matrix j, which
// lands in r[j]. Each thread gets COLUMN lane>>2, rows (lane&3)*2, +1 of every matrix.
__device__ __forceinline__ void ld_matrix_x4_trans(uint32_t* r, const uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

// XOR-swizzle on 16-byte chunks (8 halves) for rows of 128 halves (16 chunks), used by BOTH tiles
// here. Every row starts on the same bank, so xor with r & 7. c must be a multiple of 8.
__device__ __forceinline__ uint32_t swizzle(half* smem_ptr, const int r, const int c) {
    half* p = smem_ptr + r * BN + (((c >> 3) ^ (r & 7)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Blocks per SM on the RTX A4500 (sm_86): 2, same limits as the forward GEMM.
//
//   X  [K, M]   the layer's input as the forward saw it, [tokens, in].
//   dY [K, N]   gradient arriving at the layer's output, [tokens, out].
//   dW [M, N]   float, [in, out], the layout of W. OVERWRITTEN: in one backward pass every weight
//               gets exactly one gradient, so there is nothing to add to and nothing to zero first.
__global__ __launch_bounds__(THREADS, 2) void GEMM_bwd_weight(const half* __restrict__ X, const half* __restrict__ dY, float* __restrict__ dW,
    const int M, const int K, const int N) {
    /*
    STAGES * 2 * ((BK * BM) + (BK * BN)) = 49,152 bytes = exactly the 48 KB static limit.
    */
    __shared__ alignas(16) half smem[STAGES * (BK * BM + BK * BN)];
    half* const sA = smem;                       // [STAGES][BK][BM]   X tile:  rows k, 128 halves along m
    half* const sB = smem + STAGES * BK * BM;    // [STAGES][BK][BN]   dY tile: rows k, 128 halves along n

    constexpr uint32_t A_STAGE_BYTES = sizeof(half) * BK * BM;
    constexpr uint32_t B_STAGE_BYTES = sizeof(half) * BK * BN;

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

    const int begin_a_row = BM * by;              // first output row m = first COLUMN of X used
    const int begin_b_col = BN * (first_n + bx);  // first output column n = first column of dY used

    const int warp = tx >> 5;
    const int lane = tx & 31;

    const int warp_row_off = 64 * (warp / 4);
    const int warp_col_off = 32 * (warp & 3);

    // -----------------------------------------------------------------------------------
    // Everything that does not change from one k-tile to the next is computed ONCE, here.
    // -----------------------------------------------------------------------------------

    // Copy side. Both tiles have the same shape, so one (row, col) serves both: thread tx owns
    // chunk tx of each pass, and pass p is COPY_ROWS rows further down (same swizzle).
    const int copy_row = (tx << 3) / BN;
    const int copy_col = (tx << 3) & (BN - 1);

    const uint32_t a_copy_dst = swizzle(sA, copy_row, copy_col);
    const uint32_t b_copy_dst = swizzle(sB, copy_row, copy_col);

    // Global sources for k-tile 0. Both operands have one row per token (k), so both step
    // COPY_ROWS rows per pass and BK rows per k-tile; only the row lengths differ (M and N).
    const half* a_src = X  + static_cast<size_t>(copy_row) * M + (begin_a_row + copy_col);
    const half* b_src = dY + static_cast<size_t>(copy_row) * N + (begin_b_col + copy_col);
    const size_t a_pass_step = static_cast<size_t>(COPY_ROWS) * M;
    const size_t b_pass_step = static_cast<size_t>(COPY_ROWS) * N;
    const size_t a_tile_step = static_cast<size_t>(BK) * M;
    const size_t b_tile_step = static_cast<size_t>(BK) * N;

    // ldmatrix side, addresses in stage 0.
    // A (x4.trans): the mma A fragment wants, per thread, row m = lane>>2 and columns
    //   k = (lane&3)*2, +1. The tile is stored [k][m], so that is COLUMN lane>>2 of an 8x8 whose
    //   rows are k: a transposed load. The four registers of an A fragment are
    //       [0] m 0-7,  k 0-7     [1] m 8-15, k 0-7     [2] m 0-7,  k 8-15     [3] m 8-15, k 8-15
    //   so lanes 8j..8j+7 point at rows (k) (lane&7) + 8*(j>>1), column (m) 8*(j&1).
    //   (The B load below walks the same shape of tile the other way round: there the two
    //    matrices of one fragment are 8 ROWS apart, here they are 8 COLUMNS apart.)
    //   Stepping 16 rows (k_dim) leaves the swizzle alone  -> constant offset.
    //   Stepping 16 columns (m_dim) goes through the xor   -> one address per m_dim.
    // B (x4.trans), as in the forward: lanes 0-15 give k rows 0-15, lanes 16-31 the same rows
    //   8 columns to the right, so one load returns the fragments of two neighbouring n_dim.
    //   Stepping 16 rows (k_dim) leaves the swizzle alone  -> constant offset.
    //   Stepping 16 columns (n pair) goes through the xor  -> one address per pair.
    const int a_ld_row = (lane & 7) + ((lane >> 4) << 3);
    const int a_ld_col = warp_row_off + (((lane >> 3) & 1) << 3);
    const int b_ld_row = lane & 15;
    const int b_ld_col = warp_col_off + ((lane >> 4) << 3);

    const uint32_t a_ld[4] = { swizzle(sA, a_ld_row, a_ld_col),
                               swizzle(sA, a_ld_row, a_ld_col + 16),
                               swizzle(sA, a_ld_row, a_ld_col + 32),
                               swizzle(sA, a_ld_row, a_ld_col + 48) };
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
                cp_async_128(a_copy_dst + s * A_STAGE_BYTES + p * (COPY_ROWS * BM * sizeof(half)), a_src + p * a_pass_step);
            }
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(b_copy_dst + s * B_STAGE_BYTES + p * (COPY_ROWS * BN * sizeof(half)), b_src + p * b_pass_step);
            }
            a_src += a_tile_step;
            b_src += b_tile_step;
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
                cp_async_128(a_copy_dst + write * A_STAGE_BYTES + p * (COPY_ROWS * BM * sizeof(half)), a_src + p * a_pass_step);
            }
            #pragma unroll
            for (int p = 0; p < COPIES; ++p) {
                cp_async_128(b_copy_dst + write * B_STAGE_BYTES + p * (COPY_ROWS * BN * sizeof(half)), b_src + p * b_pass_step);
            }
            a_src += a_tile_step;
            b_src += b_tile_step;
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
                ld_matrix_x4_trans(rA[m_dim], a_ld[m_dim] + a_stage + k_dim * (16 * BM * sizeof(half)));
            }
            #pragma unroll
            for (int n_pair = 0; n_pair < 2; ++n_pair) {
                ld_matrix_x4_trans(rB[n_pair], b_ld[n_pair] + b_stage + k_dim * (16 * BN * sizeof(half)));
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
    // Epilogue. In the mma C layout the 4 lanes that share lane>>2 hold the 8 consecutive
    // floats of one fragment row: 32 bytes, starting on a multiple of 32 bytes (N and the tile
    // offsets are multiples of 8 floats). So one float2 store per thread writes 8 whole sectors
    // per warp, and the half kernel's parking area is not needed.
    // -----------------------------------------------------------------------------------
    const int frag_row = lane >> 2;                 // + 8 for the second pair, + 16 per m
    const int frag_col = (lane & 3) << 1;           // + 8 per n

    float* w_out = dW + static_cast<size_t>(begin_a_row + warp_row_off + frag_row) * N
                      + (begin_b_col + warp_col_off + frag_col);
    const size_t w_row8 = static_cast<size_t>(8) * N;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float* p = w_out + (2 * m) * w_row8 + (n << 3);

            *reinterpret_cast<float2*>(p)          = make_float2(rC[m][n][0], rC[m][n][1]);
            *reinterpret_cast<float2*>(p + w_row8) = make_float2(rC[m][n][2], rC[m][n][3]);
        }
    }
}

// dW [M, N] (float) = X^T * dY,  X [K, M],  dY [K, N]
cudaError_t gemm_bwd_weight_launcher(const half* X, const half* dY, float* dW, const int M, const int K, const int N, cudaStream_t stream = 0) {
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));   // 1D: the kernel maps the block id to a tile

    GEMM_bwd_weight<<<bpg, tpb, 0, stream>>>(X, dY, dW, M, K, N);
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

    // GPT-2 small, weight gradient of the MLP up-projection (step M2): dW1 = M^T * dZ
    //   M [N_tok, D],  dZ [N_tok, F],  dW1 [D, F].
    // Same three sizes as the test in forward/matmul.cu (in a different order), so the same flops.
    const int M = 768;    // D   (the layer's input width: output rows here)
    const int K = 1024;   // tokens = B * T (the reduction dim here)
    const int N = 3072;   // F   (the layer's output width)

    {
        int dev = 0, blocks_per_sm = 0;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, GEMM_bwd_weight, THREADS, 0));
        const int grid = (M / BM) * (N / BN);
        const int wave = blocks_per_sm * prop.multiProcessorCount;
        printf("occupancy: %d blocks/SM x %d SMs = %d blocks per wave; grid = %d blocks = %.2f waves\n",
               blocks_per_sm, prop.multiProcessorCount, wave, grid, (double)grid / wave);
    }

    const size_t bytes_X  = sizeof(half) * K * M;
    const size_t bytes_dY = sizeof(half) * K * N;
    const size_t bytes_dW = sizeof(float) * M * N;

    half *h_X, *h_dY; float *h_dW;
    CUDA_CHECK(cudaMallocHost(&h_X,  bytes_X));
    CUDA_CHECK(cudaMallocHost(&h_dY, bytes_dY));
    CUDA_CHECK(cudaMallocHost(&h_dW, bytes_dW));

    // Values in [-1, 1) from a small LCG; dY scaled down so the sums stay O(1).
    uint32_t seed = 777u;
    for (int i = 0; i < K * M; ++i) { seed = seed * 1664525u + 1013904223u; h_X[i]  = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }
    for (int i = 0; i < K * N; ++i) { seed = seed * 1664525u + 1013904223u; h_dY[i] = __float2half(((float)(seed >> 8) / 8388608.0f - 1.0f) * 0.125f); }

    half *d_X, *d_dY; float *d_dW;
    CUDA_CHECK(cudaMalloc(&d_X,  bytes_X));
    CUDA_CHECK(cudaMalloc(&d_dY, bytes_dY));
    CUDA_CHECK(cudaMalloc(&d_dW, bytes_dW));

    CUDA_CHECK(cudaMemcpy(d_X,  h_X,  bytes_X,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dY, h_dY, bytes_dY, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dW, 0, bytes_dW));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up (untimed): first launches pay for module load, clock ramp-up, etc.
    const int WARMUP = 50;
    for (int i = 0; i < WARMUP; ++i) {
        CUDA_CHECK(gemm_bwd_weight_launcher(d_X, d_dY, d_dW, M, K, N));
    }

    const int RUNS = 50;
    float total_ms = 0.0f;

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(gemm_bwd_weight_launcher(d_X, d_dY, d_dW, M, K, N)); }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    printf("dW = X^T dY  %d x %d x %d: %.4f ms per run (%d runs), %.1f GFLOP/s\n", M, K, N, total_ms / RUNS, RUNS, 2.0 * M * K * N / (total_ms / RUNS * 1e6));

    // Final run: the only one the profiler sees.
    CUDA_CHECK(cudaProfilerStart());
    CUDA_CHECK(gemm_bwd_weight_launcher(d_X, d_dY, d_dW, M, K, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    CUDA_CHECK(cudaMemcpy(h_dW, d_dW, bytes_dW, cudaMemcpyDeviceToHost));

    // Check against a CPU dot product in double precision. The inputs are exact halves and the
    // accumulation is fp32 all the way to the output, so the tolerance is much tighter than for
    // the half-output kernels. The sample walks over every warp piece and fragment position.
    const int CHECKS = 2048;
    int bad = 0;
    double max_err = 0.0;
    for (int t = 0; t < CHECKS; ++t) {
        const int r = (t * 131 + 7) % M;
        const int c = (t * 977 + 13) % N;
        double ref = 0.0;
        for (int k = 0; k < K; ++k) { ref += (double)__half2float(h_X[(size_t)k * M + r]) * (double)__half2float(h_dY[(size_t)k * N + c]); }
        const double got = (double)h_dW[(size_t)r * N + c];
        const double err = fabs(got - ref);
        if (err > max_err) { max_err = err; }
        if (!(err <= 1e-4 * fabs(ref) + 1e-4)) {
            if (bad < 8) { printf("MISMATCH dW[%d][%d]: got %f, expected %f\n", r, c, got, ref); }
            ++bad;
        }
    }
    printf("dW = X^T dY: %d / %d entries OK, max abs error %.2e\n", CHECKS - bad, CHECKS, max_err);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFreeHost(h_X));
    CUDA_CHECK(cudaFreeHost(h_dY));
    CUDA_CHECK(cudaFreeHost(h_dW));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_dY));
    CUDA_CHECK(cudaFree(d_dW));

    return bad == 0 ? 0 : 1;
}
