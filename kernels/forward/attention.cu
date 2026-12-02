#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>


constexpr int BM = 128;   // query rows per block (16 per warp)
constexpr int BK = 32;    // keys per tile
constexpr int BN = 64;    // head width d = D / H. 64 for every GPT-2 size (768/12, 1024/16, 1280/20, 1600/25).

constexpr unsigned int MASK = 0xffffffff;


// ---------------------------------------------------------------------------------------
// PTX wrappers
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

// Two 8x8 matrices (lanes 0-15 supply addresses). Each thread gets ROW lane>>2, elements (lane&3)*2, +1.
__device__ __forceinline__ void ld_matrix_x2(uint32_t* r, const uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(smem_addr));
}

// Same, transposed: each thread gets COLUMN lane>>2, rows (lane&3)*2, +1.
__device__ __forceinline__ void ld_matrix_x2_trans(uint32_t* r, const uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(smem_addr));
}

// c[0..3] += A(16x16) * B(16x8). Pass a reference to the first of the 4 accumulator floats.
__device__ __forceinline__ void mma(const uint32_t* a, const uint32_t* b, float& c0) {
    float* c = &c0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}


// ---------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------

// A row of an mma output tile lives in the 4 lanes that share lane >> 2,
// so the reduction is xor 2 then xor 1. (xor 4 would mix two different rows.)
__device__ __forceinline__ void wr_max(float& v1, float& v2) {
    for (int i = 2; i > 0; i >>= 1) {
        v1 = fmaxf(v1, __shfl_xor_sync(MASK, v1, i));
        v2 = fmaxf(v2, __shfl_xor_sync(MASK, v2, i));
    }
}

__device__ __forceinline__ void wr_sum(float& v1, float& v2) {
    for (int i = 2; i > 0; i >>= 1) {
        v1 += __shfl_xor_sync(MASK, v1, i);
        v2 += __shfl_xor_sync(MASK, v2, i);
    }
}

// XOR-swizzle on 16-byte chunks (8 halves) for a 64-half (128 B) row: a row is exactly 8 chunks,
// so 8 consecutive rows of the same column chunk land in 8 different chunks, i.e. all 32 banks.
// c must be a multiple of 8.
__device__ __forceinline__ uint32_t swz_ptr(half* smem_ptr, const int r, const int c, const int stride) {
    half* p = smem_ptr + r * stride + (((c >> 3) ^ (r & 7)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Two floats -> one packed half2 register, the form mma takes its A/B operands in.
__device__ __forceinline__ uint32_t pack_half2(const float a, const float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}


constexpr int Q_ELES  = BM * BN;        // 16 KB
constexpr int KV_ELES = BK * BN;        // one K or V tile, 4 KB
constexpr int SMEM_ELES = Q_ELES + 2 * KV_ELES + 2 * KV_ELES;   // Q + double-buffered K + double-buffered V = 32 KB

static_assert(BM == 128 && BK == 32 && BN == 64, "the load passes, fragment loops and swizzle below are written for 128 x 32 x 64");


// Causal self-attention for every head of every sequence in one launch:
//     out[b, t, head] = softmax(mask(Q K^T / sqrt(d))) V        mask: query t sees keys 0..t only
//
//   qkv [B*T, 3D]   output of the QKV GEMM. A row is Q | K | V, each D = H*d wide.
//                   Head h is columns h*d .. h*d+d-1 of each part, so heads are read in place by stride.
//   out [B*T, D]    merged layout: head h writes columns h*d .. h*d+d-1.
//   lse [B, H, T]   log(sum_j exp(S[t, j])) of every score row, kept for the backward pass, which
//                   rebuilds P[t, j] = exp(S[t, j] - lse[t]) from it instead of storing P [B, H, T, T].
//
// Grid = (T / BM, H, B): one block per (128 query rows, head, sequence). T % BM == 0.
//
// The mask, in three cases per (warp, key tile). A warp owns 16 query rows w0 .. w0+15, a key tile
// holds keys tile_k .. tile_k+31, both aligned, so exactly one tile straddles a warp's diagonal:
//   1. tile_k + 31 <= w0      every key is visible to every row    -> no mask work at all
//   2. the tile contains w0   some keys are ahead of some rows     -> those scores are set to -FLT_MAX
//   3. tile_k > w0 + 15       every key is ahead of every row      -> the warp skips the tile's math
// The block's key loop stops at its own last query row (NK = q_row0 + BM), so tiles that are
// case 3 for ALL 8 warps are never even loaded.
__global__ __launch_bounds__(256) void attention(const half* __restrict__ qkv, half* __restrict__ out, float* __restrict__ lse, const int T, const int H) {
    __shared__ alignas(16) half smem[SMEM_ELES];

    float acc[32] = {0.0f};       // 16 rows x 64 dims  = 8 tiles of 16x8
    uint32_t rA[4]; uint32_t rB[2];
    uint32_t rP[2][4];            // P as mma A fragments, one per 16-key block

    // [0] = row (lane >> 2), [1] = row (lane >> 2) + 8
    float r_max[2] = {-FLT_MAX, -FLT_MAX};
    float r_sum[2] = {0.0f, 0.0f};

    float attn_scale = rsqrtf(static_cast<float>(BN));

    half* sQ = smem;
    half* sK = sQ + Q_ELES;
    half* sV = sK + 2 * KV_ELES;

    int tid = threadIdx.x;

    int warp = tid >> 5;
    int lane = tid & 31;

    // Which piece of the problem this block is.
    int q_row0 = blockIdx.x * BM;   // first query row (position in the sequence) of this block
    int head   = blockIdx.y;
    int seq    = blockIdx.z;

    int D = H * BN;
    int row_stride = 3 * D;         // halves from one qkv row to the next

    // This head's Q, K and V columns, at row 0 of this sequence. Rows are row_stride apart.
    const half* gQ = qkv + static_cast<size_t>(seq) * T * row_stride + head * BN;
    const half* gK = gQ + D;
    const half* gV = gQ + 2 * D;
    half* gO = out + static_cast<size_t>(seq) * T * D + head * BN;

    // Causal: the last query row of this block is q_row0 + BM - 1, so no row here can see a key past it.
    int NK = q_row0 + BM;

    // Tile loading: a row is 8 chunks of 8 halves, so 256 threads cover 32 rows per pass.
    int load_row = tid >> 3;
    int load_col = (tid & 7) << 3;

    int warp_offset = warp << 4;            // this warp's 16 query rows inside the block
    int warp_row0 = q_row0 + warp_offset;   // ... and as positions in the sequence

    // The two query rows this thread holds scores for (mma output layout), as sequence positions.
    int row_a = warp_row0 + (lane >> 2);
    int row_b = row_a + 8;

    int write = 0; int read = 0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = load_row + (i << 5);
        cp_async_128(swz_ptr(sQ, r, load_col, BN), gQ + (q_row0 + r) * row_stride + load_col);
    }

    cp_async_128(swz_ptr(sK, load_row, load_col, BN), gK + load_row * row_stride + load_col);
    cp_async_128(swz_ptr(sV, load_row, load_col, BN), gV + load_row * row_stride + load_col);

    commit_group();
    wait_group<0>();
    __syncthreads();

    for (int tile_k = 0; tile_k < NK; tile_k += BK) {
        int next_k = tile_k + BK;
        bool has_next = next_k < NK;
        if (has_next) {
            write ^= 1;

            cp_async_128(swz_ptr(sK + write * KV_ELES, load_row, load_col, BN), gK + (next_k + load_row) * row_stride + load_col);
            cp_async_128(swz_ptr(sV + write * KV_ELES, load_row, load_col, BN), gV + (next_k + load_row) * row_stride + load_col);

            commit_group();
        }

        // Mask case 3: every key of this tile is ahead of every row of this warp. The warp has
        // nothing to add, but it still issued its share of the next tile's copies above and still
        // meets the others at the barrier below.
        if (tile_k <= warp_row0 + 15) {
            // ---- S = Q K^T : 16 rows x 32 keys = 4 tiles of 16x8, reduced over the 64 dims ----
            // mma accumulates, so the scores have to start from zero on every key tile.
            float scores[16] = {0.0f};

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                // A operand: rows = this warp's queries, 16 dims per step.
                uint32_t q_ptr = swz_ptr(sQ, warp_offset + (lane & 15), (k << 4) + ((lane >> 4) << 3), BN);
                ld_matrix_x4(rA, q_ptr);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    // B operand is K^T. K is stored [key][dim], so the 8 contiguous halves run
                    // along the reduction dim -> plain (non-trans) ldmatrix.
                    //   lanes 0-7  -> keys n*8 + 0..7, dims k*16 + 0..7
                    //   lanes 8-15 -> same keys,       dims k*16 + 8..15
                    uint32_t k_ptr = swz_ptr(sK + read * KV_ELES, (n << 3) + (lane & 7), (k << 4) + (((lane >> 3) & 1) << 3), BN);
                    ld_matrix_x2(rB, k_ptr);

                    mma(rA, rB, scores[n * 4]);
                }
            }

            #pragma unroll
            for (int i = 0; i < 16; ++i) { scores[i] *= attn_scale; }

            // ---- causal mask ----
            // Mask case 2: only the one tile that straddles this warp's diagonal gets here; case 1
            // tiles (all keys <= the warp's first row) skip it.
            // Score tile n holds keys tile_k + n*8 .. +7. This thread has columns (lane & 3)*2 and +1
            // of it, for rows row_a ([0], [1]) and row_b ([2], [3]). A key ahead of its row is
            // pushed to -FLT_MAX: it then loses every max, and exp(-FLT_MAX - r_max) is exactly 0,
            // so it adds nothing to the row sum or to P V.
            if (tile_k + BK - 1 > warp_row0) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int key = tile_k + (n << 3) + ((lane & 3) << 1);

                    if (key     > row_a) { scores[n * 4]     = -FLT_MAX; }
                    if (key + 1 > row_a) { scores[n * 4 + 1] = -FLT_MAX; }
                    if (key     > row_b) { scores[n * 4 + 2] = -FLT_MAX; }
                    if (key + 1 > row_b) { scores[n * 4 + 3] = -FLT_MAX; }
                }
            }

            // ---- online softmax ----
            // Every row keeps at least one finite score in each tile it gets here with (the tile
            // starts at or before the warp's first row), so new_max below is always finite.
            float l_max[2] = {-FLT_MAX, -FLT_MAX};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                l_max[0] = fmaxf(l_max[0], fmaxf(scores[i * 4], scores[i * 4 + 1]));
                l_max[1] = fmaxf(l_max[1], fmaxf(scores[i * 4 + 2], scores[i * 4 + 3]));
            }

            wr_max(l_max[0], l_max[1]);

            float new_max[2] = {fmaxf(l_max[0], r_max[0]), fmaxf(l_max[1], r_max[1])};

            float corr[2] = {expf(r_max[0] - new_max[0]), expf(r_max[1] - new_max[1])};

            // Rescale everything accumulated so far: all 8 output tiles.
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i * 4] *= corr[0]; acc[i * 4 + 1] *= corr[0];
                acc[i * 4 + 2] *= corr[1]; acc[i * 4 + 3] *= corr[1];
            }

            r_sum[0] *= corr[0]; r_sum[1] *= corr[1];

            r_max[0] = new_max[0]; r_max[1] = new_max[1];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float p0 = expf(scores[i * 4] - r_max[0]);
                float p1 = expf(scores[i * 4 + 1] - r_max[0]);
                float p2 = expf(scores[i * 4 + 2] - r_max[1]);
                float p3 = expf(scores[i * 4 + 3] - r_max[1]);

                r_sum[0] += p0 + p1;
                r_sum[1] += p2 + p3;

                // P never touches shared memory. The mma output (C) layout of two adjacent 16x8
                // tiles is exactly the mma input (A) layout of one 16x16 block:
                //   tile i even -> keys 0-7  of block i/2 -> fragments [0] (rows 0-7), [1] (rows 8-15)
                //   tile i odd  -> keys 8-15 of block i/2 -> fragments [2] (rows 0-7), [3] (rows 8-15)
                rP[i >> 1][(i & 1) * 2]     = pack_half2(p0, p1);
                rP[i >> 1][(i & 1) * 2 + 1] = pack_half2(p2, p3);
            }

            // ---- O += P V : 16 rows x 64 dims = 8 tiles of 16x8, reduced over the 32 keys ----
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    // B operand is V, stored [key][dim]: the 8 contiguous halves run along the
                    // OUTPUT dim, not the reduction dim -> .trans ldmatrix, lanes 0-15 supply
                    // the 16 key rows.
                    uint32_t v_ptr = swz_ptr(sV + read * KV_ELES, (k << 4) + (lane & 15), (n << 3), BN);
                    ld_matrix_x2_trans(rB, v_ptr);

                    mma(rP[k], rB, acc[n * 4]);
                }
            }
        }

        if (has_next) {
            read ^= 1; wait_group<0>(); __syncthreads();
        }
    }

    // Each thread only summed its own 2 keys per tile; finish the row sum across the 4 lanes.
    wr_sum(r_sum[0], r_sum[1]);

    float inv_sum[2] = {1.0f / r_sum[0], 1.0f / r_sum[1]};

    // The row sum was taken relative to the running max, so log-sum-exp = max + log(sum).
    // The 4 lanes of a row all hold the same two numbers now; one of them writes.
    if ((lane & 3) == 0) {
        float* lse_out = lse + (static_cast<size_t>(seq) * H + head) * T;

        lse_out[row_a] = r_max[0] + logf(r_sum[0]);
        lse_out[row_b] = r_max[1] + logf(r_sum[1]);
    }

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int c0 = (n << 3) + ((lane & 3) << 1);

        *reinterpret_cast<half2*>(gO + row_a * D + c0) = __floats2half2_rn(acc[n * 4] * inv_sum[0],     acc[n * 4 + 1] * inv_sum[0]);
        *reinterpret_cast<half2*>(gO + row_b * D + c0) = __floats2half2_rn(acc[n * 4 + 2] * inv_sum[1], acc[n * 4 + 3] * inv_sum[1]);
    }
}

// qkv [B*T, 3*H*BN], out [B*T, H*BN], lse [B, H, T].
cudaError_t attention_launcher(const half* qkv, half* out, float* lse, const int B, const int T, const int H, cudaStream_t stream = 0) {
    if ((B < 1) || (H < 1) || (T < BM) || (T % BM != 0)) { return cudaErrorInvalidValue; }

    dim3 grid(T / BM, H, B);
    attention<<<grid, 256, 0, stream>>>(qkv, out, lse, T, H);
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


int main(int argc, char** argv) {
    // The profiler starts out capturing. Switch it off straight away so only the final run is recorded.
    CUDA_CHECK(cudaFree(nullptr));
    CUDA_CHECK(cudaProfilerStop());

    // GPT-2 small: D = 768, H = 12 heads of d = 64, full context.
    const int B = 7;  // sequences
    
    const int T = 1024;                           // sequence length
    const int H = 12;                             // heads
    const int d = BN;                             // head width
    const int D = H * d;                          // model width

    const int grid = (T / BM) * H * B;
    {
        int dev = 0, blocks_per_sm = 0;
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, attention, 256, 0));
        const int wave = blocks_per_sm * prop.multiProcessorCount;
        printf("occupancy: %d blocks/SM x %d SMs = %d blocks per wave; grid = %d blocks = %.2f waves\n",
               blocks_per_sm, prop.multiProcessorCount, wave, grid, (double)grid / wave);
    }

    const size_t rows      = (size_t)B * T;
    const size_t qkv_eles  = rows * 3 * D;
    const size_t out_eles  = rows * D;
    const size_t qkv_bytes = sizeof(half) * qkv_eles;
    const size_t out_bytes = sizeof(half) * out_eles;

    half *h_qkv, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_qkv, qkv_bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, out_bytes));

    // Pseudo-random values in [-1, 1) from a small LCG, so the softmax is neither flat nor one-hot.
    uint32_t seed = 12345u;
    for (size_t i = 0; i < qkv_eles; ++i) {
        seed = seed * 1664525u + 1013904223u; h_qkv[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f);
    }

    half *d_qkv, *d_out;
    CUDA_CHECK(cudaMalloc(&d_qkv, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    const size_t lse_bytes = sizeof(float) * B * H * T;
    float *h_lse, *d_lse;
    CUDA_CHECK(cudaMallocHost(&h_lse, lse_bytes));
    CUDA_CHECK(cudaMalloc(&d_lse, lse_bytes));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, out_bytes));
    CUDA_CHECK(cudaMemset(d_lse, 0, lse_bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up (untimed): first launches pay for module load, clock ramp-up, etc.
    const int WARMUP = 50;
    for (int i = 0; i < WARMUP; ++i) {
        CUDA_CHECK(attention_launcher(d_qkv, d_out, d_lse, B, T, H));
    }

    const int RUNS = 50;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < RUNS; ++i) {
        CUDA_CHECK(attention_launcher(d_qkv, d_out, d_lse, B, T, H));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    const float ms = total_ms / RUNS;
    // Two GEMMs per head (Q K^T and P V), 2 * d flops per (query, key) pair each. With the causal
    // mask only the T (T + 1) / 2 pairs with key <= query count as useful work.
    const double gflops = (double)B * H * 4.0 * d * ((double)T * (T + 1) / 2) / (ms * 1e6);
    printf("attention B=%d T=%d H=%d d=%d: %.4f ms per run (%d runs), %.1f GFLOP/s (causal pairs only)\n", B, T, H, d, ms, RUNS, gflops);

    // Final run: the only one the profiler sees.
    CUDA_CHECK(cudaProfilerStart());
    CUDA_CHECK(attention_launcher(d_qkv, d_out, d_lse, B, T, H));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lse, d_lse, lse_bytes, cudaMemcpyDeviceToHost));

    // Check whole rows against a CPU causal softmax(Q K^T / sqrt(d)) V in double precision.
    // The rows sit on both sides of every boundary the mask logic cares about (row 0, warp edges
    // at 16, key-tile edges at 32, block edges at 128), in the first, a middle and the last head,
    // and in the first and the last sequence.
    const int check_rows[]  = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 500, 895, 896, 1022, 1023};
    const int check_heads[] = {0, H / 2, H - 1};
    const int check_seqs[]  = {0, B - 1};
    const int n_rows  = sizeof(check_rows) / sizeof(check_rows[0]);
    const int n_seqs  = B > 1 ? 2 : 1;

    int bad = 0, total = 0;
    int bad_lse = 0, total_lse = 0;
    double max_err = 0.0;
    double max_lse_err = 0.0;
    const double scale = 1.0 / sqrt((double)d);
    double* p = (double*)malloc(sizeof(double) * T);
    for (int si = 0; si < n_seqs; ++si) {
        for (int hi = 0; hi < 3; ++hi) {
            for (int ri = 0; ri < n_rows; ++ri) {
                const int b = check_seqs[si], h = check_heads[hi], r = check_rows[ri];
                const half* q_row = h_qkv + ((size_t)b * T + r) * 3 * D + h * d;

                // Keys 0..r only.
                double row_max = -1e300;
                for (int j = 0; j <= r; ++j) {
                    const half* k_row = h_qkv + ((size_t)b * T + j) * 3 * D + D + h * d;
                    double s = 0.0;
                    for (int x = 0; x < d; ++x) { s += (double)__half2float(q_row[x]) * (double)__half2float(k_row[x]); }
                    p[j] = s * scale;
                    if (p[j] > row_max) { row_max = p[j]; }
                }

                double row_sum = 0.0;
                for (int j = 0; j <= r; ++j) { p[j] = exp(p[j] - row_max); row_sum += p[j]; }

                const double lse_ref = row_max + log(row_sum);
                const double lse_got = (double)h_lse[((size_t)b * H + h) * T + r];
                const double lse_err = fabs(lse_got - lse_ref);
                if (lse_err > max_lse_err) { max_lse_err = lse_err; }
                if (!(lse_err <= 2e-3)) {
                    if (bad_lse < 8) { printf("MISMATCH lse[b %d][head %d][row %d]: got %f, expected %f\n", b, h, r, lse_got, lse_ref); }
                    ++bad_lse;
                }
                ++total_lse;

                for (int x = 0; x < d; ++x) {
                    double ref = 0.0;
                    for (int j = 0; j <= r; ++j) {
                        const half* v_row = h_qkv + ((size_t)b * T + j) * 3 * D + 2 * D + h * d;
                        ref += p[j] * (double)__half2float(v_row[x]);
                    }
                    ref /= row_sum;

                    const double got = (double)__half2float(h_out[((size_t)b * T + r) * D + h * d + x]);
                    const double err = fabs(got - ref);
                    if (err > max_err) { max_err = err; }
                    if (!(err <= 1e-2 * fabs(ref) + 2e-3)) {
                        if (bad < 8) { printf("MISMATCH out[b %d][row %d][head %d][%d]: got %f, expected %f\n", b, r, h, x, got, ref); }
                        ++bad;
                    }
                    ++total;
                }
            }
        }
    }
    free(p);
    printf("check: %d / %d entries OK, max abs error %.6f\n", total - bad, total, max_err);
    printf("lse check: %d / %d rows OK, max abs error %.6f\n", total_lse - bad_lse, total_lse, max_lse_err);
    bad += bad_lse;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFreeHost(h_lse));
    CUDA_CHECK(cudaFree(d_lse));
    CUDA_CHECK(cudaFreeHost(h_qkv));
    CUDA_CHECK(cudaFreeHost(h_out));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_out));

    return bad == 0 ? 0 : 1;
}
