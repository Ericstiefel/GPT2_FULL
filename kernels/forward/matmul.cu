#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

/*
7% off CUBLAS at this size on A4500
*/


 constexpr int BM = 128;
 constexpr int BK = 32;
 constexpr int BN = 128;


 constexpr int G = 8;

 constexpr int THREADS = 256;   // 8 warps, each owns a 64 x 32 piece of the 128 x 128 output tile
 constexpr int STAGES  = 3;     // smem pipeline depth: tiles t .. t+STAGES-1 are in smem / in flight at once
 static_assert(STAGES >= 2, "the pipeline needs one stage to read and one to fill");

 // Each thread copies whole 16-byte chunks; the copy loops below assume the chunks divide evenly.
 constexpr int A_COPIES = (BM * BK / 8) / THREADS;   // cp.async per thread per A tile (2)
 constexpr int B_COPIES = (BK * BN / 8) / THREADS;   // cp.async per thread per B tile (2)
 constexpr int A_COPY_ROWS = (THREADS * 8) / BK;     // rows of sA covered by one pass of all threads (64)
 constexpr int B_COPY_ROWS = (THREADS * 8) / BN;     // rows of sB covered by one pass of all threads (16)
 static_assert((BM * BK / 8) % THREADS == 0 && (BK * BN / 8) % THREADS == 0, "tile must split evenly over the threads");
 static_assert((THREADS * 8) % BK == 0 && (THREADS * 8) % BN == 0, "a pass of all threads must cover whole rows");
 // The hoisted addresses rely on the swizzle being the same for rows that are these far apart.
 static_assert(A_COPY_ROWS % 8 == 0 && B_COPY_ROWS % 8 == 0, "copy passes must not change the swizzle");
 static_assert(BM == 128 && BN == 128 && BK == 32, "warp layout below is written for 128 x 128 x 32");


// ---------------------------------------------------------------------------------------
// PTX wrappers (same as attention.cu)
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
__device__ __forceinline__ void ld_matrix_x4(uint32_t* r, const uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
}

// Four 8x8 matrices, transposed: each thread gets COLUMN lane>>2, rows (lane&3)*2, +1 of every
// matrix. This is the mma B layout when smem is stored [k][n]. One call yields TWO B fragments:
// {r[0], r[1]} and {r[2], r[3]}.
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

// XOR-swizzle on 16-byte chunks (8 halves) so the 8 rows one ldmatrix 8x8 reads at the same
// column chunk land in 8 different bank groups. c must be a multiple of 8.

// sA: rows of BK = 32 halves (4 chunks). Rows alternate between the two bank halves, and the
// xor has to stay inside the 4 chunks, so xor with (r >> 1) & 3.
__device__ __forceinline__ uint32_t swizzle_A(half* smem_ptr, const int r, const int c) {
    half* p = smem_ptr + r * BK + (((c >> 3) ^ ((r >> 1) & 3)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// sB: rows of BN = 128 halves (16 chunks). Every row starts on the same bank, so xor with r & 7.
__device__ __forceinline__ uint32_t swizzle_B(half* smem_ptr, const int r, const int c) {
    half* p = smem_ptr + r * BN + (((c >> 3) ^ (r & 7)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// What the epilogue does to the output tile while it is still in registers (template argument of GEMM).
constexpr int EPI_NONE      = 0;   // C = A B
constexpr int EPI_BIAS      = 1;   // C = A B + bias                                      (QKV, attention proj, MLP proj)
constexpr int EPI_BIAS_GELU = 2;   // C = gelu(A B + bias),  dgelu = gelu'(A B + bias)    (MLP up-projection)

// Blocks per SM on the RTX A4500 (sm_86): 2. Both limits say 2:
//   registers: 65,536 per SM / (256 threads * ~124 regs)    -> 2   (64 of the regs are the rC accumulators)
//   smem:      102,400 per SM / (49,152 + 1,024 driver)     -> 2
// main() prints the real number with cudaOccupancyMaxActiveBlocksPerMultiprocessor.
//
//   bias  [N]      read when EPI != EPI_NONE, otherwise unused (pass nullptr).
//   dgelu [M, N]   written when EPI == EPI_BIAS_GELU, otherwise unused (pass nullptr). It holds
//                  gelu'(z) of the pre-activation z, which is all the backward pass needs of z:
//                  dZ = dG * dgelu. Saving it instead of z costs nothing here (tanh is already
//                  computed) and turns the backward tail into one multiply.
template <int EPI>
__global__ __launch_bounds__(THREADS, 2) void GEMM(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
    const half* __restrict__ bias, half* __restrict__ dgelu, const int M, const int K, const int N) {
    /*
    STAGES * 2 * ((BM * BK) + (BK * BN)) = 49,152 bytes = exactly the 48 KB static limit.
    A 4th stage (or a bigger tile) needs dynamic shared memory + cudaFuncSetAttribute.
    */
    __shared__ alignas(16) half smem[STAGES * (BM * BK + BK * BN)];
    half* const sA = smem;                       // [STAGES][BM][BK]
    half* const sB = smem + STAGES * BM * BK;    // [STAGES][BK][BN]

    constexpr uint32_t A_STAGE_BYTES = sizeof(half) * BM * BK;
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

    const int begin_a_row = BM * by;
    const int begin_b_col = BN * (first_n + bx);

    const int warp = tx >> 5;
    const int lane = tx & 31;

    const int warp_row_off = 64 * (warp / 4);
    const int warp_col_off = 32 * (warp & 3);

    // -----------------------------------------------------------------------------------
    // Everything that does not change from one k-tile to the next is computed ONCE, here.
    // Inside the k loop only an add per address is left.
    // -----------------------------------------------------------------------------------

    // Copy side. Thread tx owns chunk tx of each pass; pass p is A_COPY_ROWS (B_COPY_ROWS) rows
    // further down. Those row steps are multiples of 8, so the swizzle is the same for every pass
    // and the smem address of pass p is just the pass-0 address plus a constant.
    const int a_copy_row = (tx << 3) / BK;
    const int a_copy_col = (tx << 3) & (BK - 1);
    const int b_copy_row = (tx << 3) / BN;
    const int b_copy_col = (tx << 3) & (BN - 1);

    const uint32_t a_copy_dst = swizzle_A(sA, a_copy_row, a_copy_col);
    const uint32_t b_copy_dst = swizzle_B(sB, b_copy_row, b_copy_col);

    // Global sources for k-tile 0; advanced by one tile after every load.
    const half* a_src = A + static_cast<size_t>(begin_a_row + a_copy_row) * K + a_copy_col;
    const half* b_src = B + static_cast<size_t>(b_copy_row) * N + (begin_b_col + b_copy_col);
    const size_t a_pass_step = static_cast<size_t>(A_COPY_ROWS) * K;
    const size_t b_pass_step = static_cast<size_t>(B_COPY_ROWS) * N;
    const size_t b_tile_step = static_cast<size_t>(BK) * N;

    // ldmatrix side, addresses in stage 0.
    // A (x4): lanes 0-15 give rows 0-15, lanes 16-31 the same rows 8 columns to the right.
    //   Stepping 16 rows (m_dim) leaves the swizzle alone  -> constant offset.
    //   Stepping 16 columns (k_dim) goes through the xor   -> one address per k_dim.
    // B (x4.trans): lanes 0-15 give k rows 0-15, lanes 16-31 the same rows 8 columns to the right,
    //   so one load returns the fragments of two neighbouring n_dim.
    //   Stepping 16 rows (k_dim) leaves the swizzle alone  -> constant offset.
    //   Stepping 16 columns (n pair) goes through the xor  -> one address per pair.
    const int a_ld_row = warp_row_off + (lane & 15);
    const int a_ld_col = (lane >> 4) << 3;
    const int b_ld_row = lane & 15;
    const int b_ld_col = warp_col_off + ((lane >> 4) << 3);

    const uint32_t a_ld[2] = { swizzle_A(sA, a_ld_row, a_ld_col),
                               swizzle_A(sA, a_ld_row, a_ld_col + 16) };
    const uint32_t b_ld[2] = { swizzle_B(sB, b_ld_row, b_ld_col),
                               swizzle_B(sB, b_ld_row, b_ld_col + 16) };

    // -----------------------------------------------------------------------------------
    // Pipeline. Tile t lives in stage t % STAGES. STAGES-1 tiles are requested before the loop;
    // iteration t then requests tile t+STAGES-1 and computes tile t. With 3 stages every copy
    // has a whole iteration of mma work to arrive in before anybody waits on it.
    // A group is committed for every tile slot even when there is nothing left to load, so
    // "all but the newest STAGES-2 groups" in wait_group always means "tile t has landed".
    // -----------------------------------------------------------------------------------
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s * BK < K) {
            // Issue the copies of k-tile s into stage s, then move the source pointers on one tile.
            #pragma unroll
            for (int p = 0; p < A_COPIES; ++p) {
                cp_async_128(a_copy_dst + s * A_STAGE_BYTES + p * (A_COPY_ROWS * BK * sizeof(half)), a_src + p * a_pass_step);
            }
            #pragma unroll
            for (int p = 0; p < B_COPIES; ++p) {
                cp_async_128(b_copy_dst + s * B_STAGE_BYTES + p * (B_COPY_ROWS * BN * sizeof(half)), b_src + p * b_pass_step);
            }
            a_src += BK;
            b_src += b_tile_step;
        }
        commit_group();
    }

    int read = 0;             // stage holding the tile being multiplied
    int write = STAGES - 1;   // stage the next request goes to (the one read from in the previous iteration)

    // Counting the tiles down (instead of tile_k up to K) is deliberate: with the up-counting form
    // nvcc puts the loop bookkeeping between the barrier and the first loads, which measured 2% slower.
    for (int tiles_left = K / BK; tiles_left > 0; --tiles_left) {
        wait_group<STAGES - 2>();
        // One barrier does both jobs: tile t is visible to every warp, and every warp is done
        // reading stage `write` (tile t-1), so it can be overwritten.
        __syncthreads();

        if (tiles_left > STAGES - 1) {
            // Issue the copies of the next k-tile into stage `write`, then move the source pointers on.
            #pragma unroll
            for (int p = 0; p < A_COPIES; ++p) {
                cp_async_128(a_copy_dst + write * A_STAGE_BYTES + p * (A_COPY_ROWS * BK * sizeof(half)), a_src + p * a_pass_step);
            }
            #pragma unroll
            for (int p = 0; p < B_COPIES; ++p) {
                cp_async_128(b_copy_dst + write * B_STAGE_BYTES + p * (B_COPY_ROWS * BN * sizeof(half)), b_src + p * b_pass_step);
            }
            a_src += BK;
            b_src += b_tile_step;
        }
        commit_group();

        const uint32_t a_stage = read * A_STAGE_BYTES;
        const uint32_t b_stage = read * B_STAGE_BYTES;

        // MMA TILE
        // The B fragment depends on (k_dim, n_dim) only and the A fragment on (k_dim, m_dim) only,
        // so per k_dim: 4 A loads + 2 B loads feed all 16 mma (was 4 A + 16 B).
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
    // Epilogue. In the mma C layout a thread holds 2 neighbouring halves per fragment, so
    // writing straight from registers puts 16 bytes into each 32-byte sector, twice. Instead
    // each warp parks its 64 x 32 piece in shared memory (free now) and writes it back out as
    // whole 16-byte chunks: every sector is written once, completely.
    // The parking area has rows of 32 halves, the same shape as sA, so it uses the same swizzle.
    // (A tail hook like bias / GELU goes on rC right here, before the parking.)
    // -----------------------------------------------------------------------------------
    static_assert(THREADS / 32 * (BM / 2) * (BN / 4) <= STAGES * (BM * BK + BK * BN), "parking area must fit in smem");
    static_assert(BN / 4 == BK, "parking rows reuse the sA row shape");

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
    const half* park_in = park + frag_row * BK + ((out_chunk ^ swz) << 3);
    const size_t c_row8 = static_cast<size_t>(8) * N;

    // ---- tail: bias ----
    // rC[m][n][0], [1] are columns frag_col, frag_col + 1 of fragment n (row frag_row);
    // [2], [3] are the same two columns 8 rows further down. The bias only depends on the column.
    if (EPI != EPI_NONE) {
        const half* bias_in = bias + begin_b_col + warp_col_off + frag_col;

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 b = __half22float2(*reinterpret_cast<const half2*>(bias_in + (n << 3)));

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                rC[m][n][0] += b.x; rC[m][n][1] += b.y;
                rC[m][n][2] += b.x; rC[m][n][3] += b.y;
            }
        }
    }

    // ---- tail: GELU (tanh form) ----
    // rC holds z. Replace it with gelu(z); gelu'(z) goes through the parking area to `dgelu`
    // first, in exactly the way C is written below.
    //   u = c (z + a z^3),  t = tanh(u)
    //   gelu(z)  = z (1 + t) / 2
    //   gelu'(z) = (1 + t) / 2  +  z (1 - t^2) c (1 + 3 a z^2) / 2
    if (EPI == EPI_BIAS_GELU) {
        constexpr float GELU_C = 0.7978845608028654f;   // sqrt(2 / pi)
        constexpr float GELU_A = 0.044715f;

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float dz[4];

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float z = rC[m][n][i];
                    const float z2 = z * z;
                    const float t = tanhf(GELU_C * (z + GELU_A * z * z2));
                    const float h = 0.5f * (1.0f + t);

                    rC[m][n][i] = z * h;
                    dz[i] = h + 0.5f * z * (1.0f - t * t) * GELU_C * (1.0f + 3.0f * GELU_A * z2);
                }

                half* p = park + (frag_row + (m << 4)) * BK + ((n ^ swz) << 3) + frag_col;

                *reinterpret_cast<half2*>(p)          = __floats2half2_rn(dz[0], dz[1]);
                *reinterpret_cast<half2*>(p + 8 * BK) = __floats2half2_rn(dz[2], dz[3]);
            }
        }

        __syncwarp();

        #pragma unroll
        for (int p = 0; p < BM / 2 / 8; ++p) {
            *reinterpret_cast<uint4*>(dgelu + out_off + p * c_row8) = *reinterpret_cast<const uint4*>(park_in + p * (8 * BK));
        }

        // The parking area is reused for C: every lane must be done reading it.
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
        *reinterpret_cast<uint4*>(C + out_off + p * c_row8) = *reinterpret_cast<const uint4*>(park_in + p * (8 * BK));
    }
}

// C [M, N] = A [M, K] * B [K, N]
cudaError_t gemm_launcher(const half* A, const half* B, half* C, const int M, const int K, const int N, cudaStream_t stream = 0) {
    // M, K, N are runtime values, so this has to be a runtime check (static_assert only works on compile-time constants).
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));   // 1D: the kernel maps the block id to a tile (see TILE_GROUP)

    GEMM<EPI_NONE><<<bpg, tpb, 0, stream>>>(A, B, C, nullptr, nullptr, M, K, N);
    return cudaGetLastError();   // catches launch failures (bad config, too much smem, ...)
}

// C [M, N] = A [M, K] * B [K, N] + bias [N]
cudaError_t gemm_bias_launcher(const half* A, const half* B, const half* bias, half* C, const int M, const int K, const int N, cudaStream_t stream = 0) {
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));

    GEMM<EPI_BIAS><<<bpg, tpb, 0, stream>>>(A, B, C, bias, nullptr, M, K, N);
    return cudaGetLastError();
}

// C [M, N] = gelu(A [M, K] * B [K, N] + bias [N]),  dgelu [M, N] = gelu'(same pre-activation)
cudaError_t gemm_bias_gelu_launcher(const half* A, const half* B, const half* bias, half* C, half* dgelu, const int M, const int K, const int N, cudaStream_t stream = 0) {
    if ((M % BM != 0) || (K % BK != 0) || (N % BN != 0)) { return cudaErrorInvalidValue; }

    dim3 tpb(THREADS);
    dim3 bpg((M / BM) * (N / BN));

    GEMM<EPI_BIAS_GELU><<<bpg, tpb, 0, stream>>>(A, B, C, bias, dgelu, M, K, N);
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
    // The profiler starts out capturing. Switch it off straight away so nothing before
    // cudaProfilerStart() below is recorded. The stop is ignored if no CUDA context exists
    // yet, so force one into existence first with a do-nothing call.
    CUDA_CHECK(cudaFree(nullptr));
    CUDA_CHECK(cudaProfilerStop());

    // GPT-2 small, MLP up-projection (step M2): [N_tok, D] x [D, F] -> [N_tok, F]
    const int M = 1024;   // tokens = B * T (B = 1, T = 1024)
    const int K = 768;    // D
    const int N = 3072;   // F = 4 * D

    // Blocks per wave = (blocks that fit on one SM at once) x (number of SMs). The runtime works
    // the first factor out from the kernel's registers / shared memory / thread count.
    {
        int dev = 0, blocks_per_sm = 0;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, GEMM<EPI_NONE>, THREADS, 0));
        const int grid = (M / BM) * (N / BN);
        const int wave = blocks_per_sm * prop.multiProcessorCount;
        printf("occupancy: %d blocks/SM x %d SMs = %d blocks per wave; grid = %d blocks = %.2f waves\n",
               blocks_per_sm, prop.multiProcessorCount, wave, grid, (double)grid / wave);
    }

    const size_t bytes_A = sizeof(half) * M * K;
    const size_t bytes_B = sizeof(half) * K * N;
    const size_t bytes_C = sizeof(half) * M * N;

    // Pinned (page-locked) host memory. Needed for cudaMemcpyAsync to really be asynchronous.
    half *h_A, *h_B, *h_C;
    CUDA_CHECK(cudaMallocHost(&h_A, bytes_A));
    CUDA_CHECK(cudaMallocHost(&h_B, bytes_B));
    CUDA_CHECK(cudaMallocHost(&h_C, bytes_C));

    for (int i = 0; i < M * K; ++i) { h_A[i] = __float2half((float)(i % 17) / 51.0f); }
    for (int i = 0; i < K * N; ++i) { h_B[i] = __float2half((float)(i % 21) / 31.0f); }

    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    // A stream is an ordered queue of GPU work. Calls that take a stream return to the CPU
    // immediately; the work runs later, in the order it was queued on that stream.
    cudaStream_t s1;
    CUDA_CHECK(cudaStreamCreate(&s1));

    // Queued on s1, so they are guaranteed to finish before any kernel queued on s1 after them.
    CUDA_CHECK(cudaMemcpyAsync(d_A, h_A, bytes_A, cudaMemcpyHostToDevice, s1));
    CUDA_CHECK(cudaMemcpyAsync(d_B, h_B, bytes_B, cudaMemcpyHostToDevice, s1));

    // An event is a marker you drop into a stream's queue. The GPU timestamps it when it
    // reaches that point in the queue. Creating an event does not tie it to a stream; recording it does.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up (untimed): first launches pay for module load, clock ramp-up, etc.
    const int WARMUP = 50;
    for (int i = 0; i < WARMUP; ++i) {
        CUDA_CHECK(gemm_launcher(d_A, d_B, d_C, M, K, N, s1));
    }

    // Timed runs: start marker, kernels, stop marker, all on the same stream.
    const int RUNS = 50;
    CUDA_CHECK(cudaEventRecord(start, s1));
    for (int i = 0; i < RUNS; ++i) {
        CUDA_CHECK(gemm_launcher(d_A, d_B, d_C, M, K, N, s1));
    }
    CUDA_CHECK(cudaEventRecord(stop, s1));

    // Everything above was only queued. Block the CPU until the stop marker has been reached.
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float ms = total_ms / RUNS;
    const double gflops = 2.0 * M * K * N / (ms * 1e6);
    printf("GEMM %d x %d x %d: %.4f ms per run (%d runs), %.1f GFLOP/s\n", M, K, N, ms, RUNS, gflops);

    // Final run: the only one the profiler sees. The stream is idle here (we waited on `stop`),
    // and we wait again before stopping so the whole kernel falls inside the capture window.
    CUDA_CHECK(cudaProfilerStart());
    CUDA_CHECK(gemm_launcher(d_A, d_B, d_C, M, K, N, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaProfilerStop());

    // Copy the result back and spot-check a few entries against a CPU dot product.
    CUDA_CHECK(cudaMemcpyAsync(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    int bad = 0;
    const int CHECKS = 16;
    for (int t = 0; t < CHECKS; ++t) {
        const int r = (t * 131 + 7) % M;
        const int c = (t * 977 + 13) % N;
        float ref = 0.0f;
        for (int k = 0; k < K; ++k) { ref += __half2float(h_A[r * K + k]) * __half2float(h_B[k * N + c]); }
        const float got = __half2float(h_C[r * N + c]);
        if (fabsf(got - ref) > 1e-2f * fabsf(ref) + 1e-2f) {
            printf("MISMATCH C[%d][%d]: got %f, expected %f\n", r, c, got, ref);
            ++bad;
        }
    }
    printf("spot check: %d / %d entries OK\n", CHECKS - bad, CHECKS);

    // ---- the two tails: + bias, and + bias + GELU (which also writes gelu') ----
    // A and B above are all positive, which would leave GELU in its linear region. Re-fill them
    // with values in [-1, 1) so the pre-activations land on both sides of zero.
    {
        uint32_t seed = 2024u;
        for (int i = 0; i < M * K; ++i) { seed = seed * 1664525u + 1013904223u; h_A[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }
        for (int i = 0; i < K * N; ++i) { seed = seed * 1664525u + 1013904223u; h_B[i] = __float2half(((float)(seed >> 8) / 8388608.0f - 1.0f) * 0.125f); }

        const size_t bytes_bias = sizeof(half) * N;
        half *h_bias, *h_D, *d_bias, *d_D;
        CUDA_CHECK(cudaMallocHost(&h_bias, bytes_bias));
        CUDA_CHECK(cudaMallocHost(&h_D, bytes_C));
        CUDA_CHECK(cudaMalloc(&d_bias, bytes_bias));
        CUDA_CHECK(cudaMalloc(&d_D, bytes_C));
        for (int i = 0; i < N; ++i) { seed = seed * 1664525u + 1013904223u; h_bias[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }

        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias, bytes_bias, cudaMemcpyHostToDevice));

        const int TAIL_CHECKS = 512;

        // + bias
        CUDA_CHECK(gemm_bias_launcher(d_A, d_B, d_bias, d_C, M, K, N));
        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

        int bad_bias = 0;
        for (int t = 0; t < TAIL_CHECKS; ++t) {
            const int r = (t * 131 + 7) % M;
            const int c = (t * 977 + 13) % N;
            double z = (double)__half2float(h_bias[c]);
            for (int k = 0; k < K; ++k) { z += (double)__half2float(h_A[r * K + k]) * (double)__half2float(h_B[k * N + c]); }
            const double got = (double)__half2float(h_C[(size_t)r * N + c]);
            if (!(fabs(got - z) <= 1e-2 * fabs(z) + 2e-3)) {
                if (bad_bias < 8) { printf("MISMATCH bias C[%d][%d]: got %f, expected %f\n", r, c, got, z); }
                ++bad_bias;
            }
        }
        printf("bias tail: %d / %d entries OK\n", TAIL_CHECKS - bad_bias, TAIL_CHECKS);

        // + bias + GELU
        CUDA_CHECK(gemm_bias_gelu_launcher(d_A, d_B, d_bias, d_C, d_D, M, K, N));
        CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_D, d_D, bytes_C, cudaMemcpyDeviceToHost));

        int bad_gelu = 0;
        double z_min = 1e300, z_max = -1e300;
        for (int t = 0; t < TAIL_CHECKS; ++t) {
            const int r = (t * 131 + 7) % M;
            const int c = (t * 977 + 13) % N;
            double z = (double)__half2float(h_bias[c]);
            for (int k = 0; k < K; ++k) { z += (double)__half2float(h_A[r * K + k]) * (double)__half2float(h_B[k * N + c]); }
            if (z < z_min) { z_min = z; }
            if (z > z_max) { z_max = z; }

            const double gc = 0.7978845608028654, ga = 0.044715;
            const double th = tanh(gc * (z + ga * z * z * z));
            const double ref_g = 0.5 * z * (1.0 + th);
            const double ref_d = 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * gc * (1.0 + 3.0 * ga * z * z);

            const double got_g = (double)__half2float(h_C[(size_t)r * N + c]);
            const double got_d = (double)__half2float(h_D[(size_t)r * N + c]);
            if (!(fabs(got_g - ref_g) <= 1e-2 * fabs(ref_g) + 2e-3) || !(fabs(got_d - ref_d) <= 1e-2 * fabs(ref_d) + 2e-3)) {
                if (bad_gelu < 8) { printf("MISMATCH gelu [%d][%d]: z %f, gelu got %f expected %f, gelu' got %f expected %f\n", r, c, z, got_g, ref_g, got_d, ref_d); }
                ++bad_gelu;
            }
        }
        printf("bias + GELU tail: %d / %d entries OK (gelu and gelu'), z in [%.2f, %.2f]\n", TAIL_CHECKS - bad_gelu, TAIL_CHECKS, z_min, z_max);
        bad += bad_bias + bad_gelu;

        // Timing of the two tails next to the plain kernel above.
        CUDA_CHECK(cudaEventRecord(start, s1));
        for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(gemm_bias_launcher(d_A, d_B, d_bias, d_C, M, K, N, s1)); }
        CUDA_CHECK(cudaEventRecord(stop, s1));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        printf("GEMM + bias:        %.4f ms per run\n", total_ms / RUNS);

        CUDA_CHECK(cudaEventRecord(start, s1));
        for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(gemm_bias_gelu_launcher(d_A, d_B, d_bias, d_C, d_D, M, K, N, s1)); }
        CUDA_CHECK(cudaEventRecord(stop, s1));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        printf("GEMM + bias + GELU: %.4f ms per run\n", total_ms / RUNS);

        CUDA_CHECK(cudaFreeHost(h_bias));
        CUDA_CHECK(cudaFreeHost(h_D));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_D));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return bad == 0 ? 0 : 1;
}
