#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

/*
Backward of forward/attention.cu. Per (sequence, head), with s = 1 / sqrt(d):

    forward:   S = s Q K^T,   P = softmax(mask(S)),   O = P V
    backward:  dV = P^T dO
               dP = dO V^T
               dS = P * (dP - a),        a_i = sum_j P_ij dP_ij = dO_i . O_i      (one dot product per query row)
               dQ = s dS K
               dK = s dS^T Q

Neither P nor dP nor dS is ever stored. P is rebuilt tile by tile from Q, K and the row
log-sum-exp the forward saved:  P_ij = exp(S_ij - lse_i).  A masked entry (key j ahead of query i)
has P_ij = 0, and then dS_ij = 0 too, so the mask needs nothing beyond that.

Two kernels, because the outputs accumulate along different axes:
    attention_bwd_q    a block owns 128 QUERY rows and walks over the keys:   dQ_i  = sum over keys j <= i
    attention_bwd_kv   a block owns 128 KEY rows and walks over the queries:  dK_j, dV_j = sum over queries i >= j
Each keeps its sums in registers, so nobody needs atomics. The price is that P is rebuilt twice.

   qkv     [B*T, 3D]   what the forward read: a row is Q | K | V.
   out     [B*T, D]    what the forward wrote (O).
   d_out   [B*T, D]    gradient arriving at O.
   lse     [B, H, T]   what the forward wrote.
   d_qkv   [B*T, 3D]   written here: a row is dQ | dK | dV. This is dY of the QKV linear layer.
   row_dot [B, H, T]   scratch: a_i. Written by attention_bwd_q, read by attention_bwd_kv,
                       so the q kernel has to run first.
*/

constexpr int BM = 128;   // rows a block owns (16 per warp): queries in the q kernel, keys in the kv kernel
constexpr int BK = 32;    // rows per tile of the other side
constexpr int BN = 64;    // head width d = D / H. 64 for every GPT-2 size.

constexpr unsigned int MASK = 0xffffffff;


// ---------------------------------------------------------------------------------------
// PTX wrappers (same as forward/attention.cu)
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
// Small helpers (same as forward/attention.cu)
// ---------------------------------------------------------------------------------------

// A row of an mma output tile lives in the 4 lanes that share lane >> 2,
// so the reduction is xor 2 then xor 1.
__device__ __forceinline__ void wr_sum(float& v1, float& v2) {
    for (int i = 2; i > 0; i >>= 1) {
        v1 += __shfl_xor_sync(MASK, v1, i);
        v2 += __shfl_xor_sync(MASK, v2, i);
    }
}

// XOR-swizzle on 16-byte chunks (8 halves) for a 64-half (128 B) row. c must be a multiple of 8.
__device__ __forceinline__ uint32_t swz_ptr(half* smem_ptr, const int r, const int c, const int stride) {
    half* p = smem_ptr + r * stride + (((c >> 3) ^ (r & 7)) << 3);
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Two floats -> one packed half2 register, the form mma takes its A/B operands in.
__device__ __forceinline__ uint32_t pack_half2(const float a, const float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}


constexpr int BLOCK_ELES = BM * BN;     // the rows a block owns, one tensor: 16 KB
constexpr int TILE_ELES  = BK * BN;     // one tile of the other side, one tensor: 4 KB
// Two block-resident tensors + two double-buffered tile tensors = 48 KB, in both kernels.
constexpr int SMEM_ELES = 2 * BLOCK_ELES + 2 * 2 * TILE_ELES;

static_assert(BM == 128 && BK == 32 && BN == 64, "the load passes, fragment loops and swizzle below are written for 128 x 32 x 64");


// =======================================================================================
// dQ.  Grid = (T / BM, H, B): one block per (128 query rows, head, sequence), like the forward.
//
// Per key tile, per warp (16 query rows x 32 keys):
//     S  = Q  K^T      scores,        reduced over the 64 dims      (as in the forward)
//     dP = dO V^T      same shape,    reduced over the 64 dims      (same code, other two tensors)
//     P  = exp(s S - lse),   dS = s P (dP - a)                      (in registers)
//     dQ += dS K       16 rows x 64 dims, reduced over the 32 keys  (the forward's P V, with dS and K)
// The mask cases are the forward's: tiles past the block's last query row are never loaded,
// and a warp skips the tiles that lie entirely ahead of its own rows.
// =======================================================================================
__global__ __launch_bounds__(256) void attention_bwd_q(const half* __restrict__ qkv, const half* __restrict__ out, const half* __restrict__ d_out,
    const float* __restrict__ lse, half* __restrict__ d_qkv, float* __restrict__ row_dot, const int T, const int H) {
    __shared__ alignas(16) half smem[SMEM_ELES];

    float acc[32] = {0.0f};       // dQ: 16 rows x 64 dims = 8 tiles of 16x8
    uint32_t rA[4]; uint32_t rB[2];
    uint32_t rS[2][4];            // dS as mma A fragments, one per 16-key block

    const float attn_scale = rsqrtf(static_cast<float>(BN));

    half* sQ = smem;                    // [BM][BN]      this block's query rows of Q
    half* sG = sQ + BLOCK_ELES;         // [BM][BN]      this block's query rows of dO
    half* sK = sG + BLOCK_ELES;         // [2][BK][BN]   key tile, double-buffered
    half* sV = sK + 2 * TILE_ELES;      // [2][BK][BN]   value tile, double-buffered

    int tid = threadIdx.x;

    int warp = tid >> 5;
    int lane = tid & 31;

    int q_row0 = blockIdx.x * BM;   // first query row (position in the sequence) of this block
    int head   = blockIdx.y;
    int seq    = blockIdx.z;

    int D = H * BN;
    int row_stride = 3 * D;         // halves from one qkv row to the next

    // This head's columns, at row 0 of this sequence.
    const half* gQ = qkv + static_cast<size_t>(seq) * T * row_stride + head * BN;
    const half* gK = gQ + D;
    const half* gV = gQ + 2 * D;
    const half* gO = out   + static_cast<size_t>(seq) * T * D + head * BN;
    const half* gG = d_out + static_cast<size_t>(seq) * T * D + head * BN;
    half* gdQ = d_qkv + static_cast<size_t>(seq) * T * row_stride + head * BN;

    const float* lse_in = lse     + (static_cast<size_t>(seq) * H + head) * T;
    float* dot_out      = row_dot + (static_cast<size_t>(seq) * H + head) * T;

    // Causal: no query row of this block can see a key past the block's last row.
    int NK = q_row0 + BM;

    // Tile loading: a row is 8 chunks of 8 halves, so 256 threads cover 32 rows per pass.
    int load_row = tid >> 3;
    int load_col = (tid & 7) << 3;

    int warp_offset = warp << 4;            // this warp's 16 query rows inside the block
    int warp_row0 = q_row0 + warp_offset;   // ... and as positions in the sequence

    // The two query rows this thread holds values for (mma output layout), as sequence positions.
    int row_a = warp_row0 + (lane >> 2);
    int row_b = row_a + 8;

    int write = 0; int read = 0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = load_row + (i << 5);
        cp_async_128(swz_ptr(sQ, r, load_col, BN), gQ + (q_row0 + r) * row_stride + load_col);
        cp_async_128(swz_ptr(sG, r, load_col, BN), gG + (q_row0 + r) * D + load_col);
    }

    cp_async_128(swz_ptr(sK, load_row, load_col, BN), gK + load_row * row_stride + load_col);
    cp_async_128(swz_ptr(sV, load_row, load_col, BN), gV + load_row * row_stride + load_col);

    commit_group();

    // ---- the row term a_i = dO_i . O_i, while the copies above are in flight ----
    // The 4 lanes of a row split its 64 dims between them, 16 each, then add up.
    float dot[2] = {0.0f, 0.0f};
    int dim0 = (lane & 3) << 4;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 o_a = __half22float2(*reinterpret_cast<const half2*>(gO + row_a * D + dim0 + 2 * i));
        const float2 g_a = __half22float2(*reinterpret_cast<const half2*>(gG + row_a * D + dim0 + 2 * i));
        const float2 o_b = __half22float2(*reinterpret_cast<const half2*>(gO + row_b * D + dim0 + 2 * i));
        const float2 g_b = __half22float2(*reinterpret_cast<const half2*>(gG + row_b * D + dim0 + 2 * i));

        dot[0] += o_a.x * g_a.x + o_a.y * g_a.y;
        dot[1] += o_b.x * g_b.x + o_b.y * g_b.y;
    }

    wr_sum(dot[0], dot[1]);

    // Kept for the kv kernel, which needs a_i per query COLUMN and has no cheap way to rebuild it.
    if ((lane & 3) == 0) {
        dot_out[row_a] = dot[0];
        dot_out[row_b] = dot[1];
    }

    const float row_lse[2] = {lse_in[row_a], lse_in[row_b]};

    wait_group<0>();
    __syncthreads();

    for (int tile_k = 0; tile_k < NK; tile_k += BK) {
        int next_k = tile_k + BK;
        bool has_next = next_k < NK;
        if (has_next) {
            write ^= 1;

            cp_async_128(swz_ptr(sK + write * TILE_ELES, load_row, load_col, BN), gK + (next_k + load_row) * row_stride + load_col);
            cp_async_128(swz_ptr(sV + write * TILE_ELES, load_row, load_col, BN), gV + (next_k + load_row) * row_stride + load_col);

            commit_group();
        }

        // Every key of this tile ahead of every row of this warp: nothing to add.
        if (tile_k <= warp_row0 + 15) {
            // ---- S = Q K^T and dP = dO V^T : 16 rows x 32 keys = 4 tiles of 16x8 each ----
            float scores[16] = {0.0f};
            float dp[16] = {0.0f};

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                // A operand: rows = this warp's queries, 16 dims per step.
                uint32_t q_ptr = swz_ptr(sQ, warp_offset + (lane & 15), (k << 4) + ((lane >> 4) << 3), BN);
                ld_matrix_x4(rA, q_ptr);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    // B operand is K^T. K is stored [key][dim], contiguous along the reduction dim -> plain ldmatrix.
                    uint32_t k_ptr = swz_ptr(sK + read * TILE_ELES, (n << 3) + (lane & 7), (k << 4) + (((lane >> 3) & 1) << 3), BN);
                    ld_matrix_x2(rB, k_ptr);

                    mma(rA, rB, scores[n * 4]);
                }
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                // The same product with dO in place of Q and V in place of K.
                uint32_t g_ptr = swz_ptr(sG, warp_offset + (lane & 15), (k << 4) + ((lane >> 4) << 3), BN);
                ld_matrix_x4(rA, g_ptr);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t v_ptr = swz_ptr(sV + read * TILE_ELES, (n << 3) + (lane & 7), (k << 4) + (((lane >> 3) & 1) << 3), BN);
                    ld_matrix_x2(rB, v_ptr);

                    mma(rA, rB, dp[n * 4]);
                }
            }

            // ---- P = exp(s S - lse),  dS = s P (dP - a) ----
            // Tile i holds keys tile_k + i*8 .. +7. This thread has columns (lane & 3)*2 and +1
            // of it, for rows row_a ([0], [1]) and row_b ([2], [3]). A key ahead of its row has P = 0.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int key = tile_k + (i << 3) + ((lane & 3) << 1);

                float p0 = (key     <= row_a) ? expf(scores[i * 4]     * attn_scale - row_lse[0]) : 0.0f;
                float p1 = (key + 1 <= row_a) ? expf(scores[i * 4 + 1] * attn_scale - row_lse[0]) : 0.0f;
                float p2 = (key     <= row_b) ? expf(scores[i * 4 + 2] * attn_scale - row_lse[1]) : 0.0f;
                float p3 = (key + 1 <= row_b) ? expf(scores[i * 4 + 3] * attn_scale - row_lse[1]) : 0.0f;

                float s0 = p0 * (dp[i * 4]     - dot[0]) * attn_scale;
                float s1 = p1 * (dp[i * 4 + 1] - dot[0]) * attn_scale;
                float s2 = p2 * (dp[i * 4 + 2] - dot[1]) * attn_scale;
                float s3 = p3 * (dp[i * 4 + 3] - dot[1]) * attn_scale;

                // mma output (C) layout of two adjacent 16x8 tiles = mma input (A) layout of one 16x16 block.
                rS[i >> 1][(i & 1) * 2]     = pack_half2(s0, s1);
                rS[i >> 1][(i & 1) * 2 + 1] = pack_half2(s2, s3);
            }

            // ---- dQ += dS K : 16 rows x 64 dims = 8 tiles of 16x8, reduced over the 32 keys ----
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    // B operand is K, stored [key][dim]: contiguous along the OUTPUT dim -> .trans ldmatrix.
                    uint32_t k_ptr = swz_ptr(sK + read * TILE_ELES, (k << 4) + (lane & 15), (n << 3), BN);
                    ld_matrix_x2_trans(rB, k_ptr);

                    mma(rS[k], rB, acc[n * 4]);
                }
            }
        }

        if (has_next) {
            read ^= 1; wait_group<0>(); __syncthreads();
        }
    }

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int c0 = (n << 3) + ((lane & 3) << 1);

        *reinterpret_cast<half2*>(gdQ + row_a * row_stride + c0) = __floats2half2_rn(acc[n * 4],     acc[n * 4 + 1]);
        *reinterpret_cast<half2*>(gdQ + row_b * row_stride + c0) = __floats2half2_rn(acc[n * 4 + 2], acc[n * 4 + 3]);
    }
}


// =======================================================================================
// dK and dV.  Grid = (T / BM, H, B): one block per (128 KEY rows, head, sequence).
//
// Everything is the q kernel with queries and keys swapped: the block's rows are keys, the tiles
// are queries, and the 16 x 32 pieces a warp builds are the TRANSPOSES of the q kernel's:
//     S^T  = K Q^T        [key][query]
//     dP^T = V dO^T       [key][query]
//     P^T  = exp(s S^T - lse),   dS^T = s P^T (dP^T - a)        lse and a now go with the COLUMN (query)
//     dV += P^T  dO       16 keys x 64 dims, reduced over the 32 queries
//     dK += dS^T Q        16 keys x 64 dims, reduced over the 32 queries
// Causal the other way round: key j is seen by queries i >= j, so the query loop starts at the
// block's own first row and runs to T. Early key blocks do the most work.
// =======================================================================================
// The second launch bound asks for 2 blocks per SM, i.e. at most 128 registers per thread. Left
// to itself nvcc takes more than that for the two accumulators and lands on 1 block per SM.
__global__ __launch_bounds__(256, 2) void attention_bwd_kv(const half* __restrict__ qkv, const half* __restrict__ d_out,
    const float* __restrict__ lse, const float* __restrict__ row_dot, half* __restrict__ d_qkv, const int T, const int H) {
    __shared__ alignas(16) half smem[SMEM_ELES];

    float acc_k[32] = {0.0f};     // dK: 16 keys x 64 dims = 8 tiles of 16x8
    float acc_v[32] = {0.0f};     // dV: same
    uint32_t rA[4]; uint32_t rB[2];
    uint32_t rP[2][4];            // P^T  as mma A fragments, one per 16-query block
    uint32_t rS[2][4];            // dS^T as mma A fragments

    const float attn_scale = rsqrtf(static_cast<float>(BN));

    half* sK = smem;                    // [BM][BN]      this block's key rows of K
    half* sV = sK + BLOCK_ELES;         // [BM][BN]      this block's key rows of V
    half* sQ = sV + BLOCK_ELES;         // [2][BK][BN]   query tile of Q, double-buffered
    half* sG = sQ + 2 * TILE_ELES;      // [2][BK][BN]   query tile of dO, double-buffered

    int tid = threadIdx.x;

    int warp = tid >> 5;
    int lane = tid & 31;

    int k_row0 = blockIdx.x * BM;   // first key row (position in the sequence) of this block
    int head   = blockIdx.y;
    int seq    = blockIdx.z;

    int D = H * BN;
    int row_stride = 3 * D;

    const half* gQ = qkv + static_cast<size_t>(seq) * T * row_stride + head * BN;
    const half* gK = gQ + D;
    const half* gV = gQ + 2 * D;
    const half* gG = d_out + static_cast<size_t>(seq) * T * D + head * BN;
    half* gdK = d_qkv + static_cast<size_t>(seq) * T * row_stride + D + head * BN;
    half* gdV = gdK + D;

    const float* lse_in = lse     + (static_cast<size_t>(seq) * H + head) * T;
    const float* dot_in = row_dot + (static_cast<size_t>(seq) * H + head) * T;

    int load_row = tid >> 3;
    int load_col = (tid & 7) << 3;

    int warp_offset = warp << 4;            // this warp's 16 key rows inside the block
    int warp_row0 = k_row0 + warp_offset;   // ... and as positions in the sequence

    // The two key rows this thread holds values for (mma output layout), as sequence positions.
    int key_a = warp_row0 + (lane >> 2);
    int key_b = key_a + 8;

    int write = 0; int read = 0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = load_row + (i << 5);
        cp_async_128(swz_ptr(sK, r, load_col, BN), gK + (k_row0 + r) * row_stride + load_col);
        cp_async_128(swz_ptr(sV, r, load_col, BN), gV + (k_row0 + r) * row_stride + load_col);
    }

    // The first query tile is the one that starts at the block's own first key.
    cp_async_128(swz_ptr(sQ, load_row, load_col, BN), gQ + (k_row0 + load_row) * row_stride + load_col);
    cp_async_128(swz_ptr(sG, load_row, load_col, BN), gG + (k_row0 + load_row) * D + load_col);

    commit_group();
    wait_group<0>();
    __syncthreads();

    for (int tile_q = k_row0; tile_q < T; tile_q += BK) {
        int next_q = tile_q + BK;
        bool has_next = next_q < T;
        if (has_next) {
            write ^= 1;

            cp_async_128(swz_ptr(sQ + write * TILE_ELES, load_row, load_col, BN), gQ + (next_q + load_row) * row_stride + load_col);
            cp_async_128(swz_ptr(sG + write * TILE_ELES, load_row, load_col, BN), gG + (next_q + load_row) * D + load_col);

            commit_group();
        }

        // Every query of this tile before every key of this warp: none of them sees any of these keys.
        if (tile_q + BK - 1 >= warp_row0) {
            // ---- S^T = K Q^T and dP^T = V dO^T : 16 keys x 32 queries = 4 tiles of 16x8 each ----
            float st[16] = {0.0f};
            float dpt[16] = {0.0f};

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                // A operand: rows = this warp's keys, 16 dims per step.
                uint32_t k_ptr = swz_ptr(sK, warp_offset + (lane & 15), (k << 4) + ((lane >> 4) << 3), BN);
                ld_matrix_x4(rA, k_ptr);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    // B operand is Q^T. Q is stored [query][dim], contiguous along the reduction dim -> plain ldmatrix.
                    uint32_t q_ptr = swz_ptr(sQ + read * TILE_ELES, (n << 3) + (lane & 7), (k << 4) + (((lane >> 3) & 1) << 3), BN);
                    ld_matrix_x2(rB, q_ptr);

                    mma(rA, rB, st[n * 4]);
                }
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t v_ptr = swz_ptr(sV, warp_offset + (lane & 15), (k << 4) + ((lane >> 4) << 3), BN);
                ld_matrix_x4(rA, v_ptr);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t g_ptr = swz_ptr(sG + read * TILE_ELES, (n << 3) + (lane & 7), (k << 4) + (((lane >> 3) & 1) << 3), BN);
                    ld_matrix_x2(rB, g_ptr);

                    mma(rA, rB, dpt[n * 4]);
                }
            }

            // ---- P^T = exp(s S^T - lse),  dS^T = s P^T (dP^T - a) ----
            // Tile i holds queries tile_q + i*8 .. +7. This thread has columns (lane & 3)*2 and +1
            // of it (queries qy, qy + 1), for rows key_a ([0], [1]) and key_b ([2], [3]).
            // lse and a belong to the query, i.e. to the column. A query before its key has P = 0.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int qy = tile_q + (i << 3) + ((lane & 3) << 1);

                float l0 = lse_in[qy];     float l1 = lse_in[qy + 1];
                float a0 = dot_in[qy];     float a1 = dot_in[qy + 1];

                float p0 = (qy     >= key_a) ? expf(st[i * 4]     * attn_scale - l0) : 0.0f;
                float p1 = (qy + 1 >= key_a) ? expf(st[i * 4 + 1] * attn_scale - l1) : 0.0f;
                float p2 = (qy     >= key_b) ? expf(st[i * 4 + 2] * attn_scale - l0) : 0.0f;
                float p3 = (qy + 1 >= key_b) ? expf(st[i * 4 + 3] * attn_scale - l1) : 0.0f;

                float s0 = p0 * (dpt[i * 4]     - a0) * attn_scale;
                float s1 = p1 * (dpt[i * 4 + 1] - a1) * attn_scale;
                float s2 = p2 * (dpt[i * 4 + 2] - a0) * attn_scale;
                float s3 = p3 * (dpt[i * 4 + 3] - a1) * attn_scale;

                rP[i >> 1][(i & 1) * 2]     = pack_half2(p0, p1);
                rP[i >> 1][(i & 1) * 2 + 1] = pack_half2(p2, p3);
                rS[i >> 1][(i & 1) * 2]     = pack_half2(s0, s1);
                rS[i >> 1][(i & 1) * 2 + 1] = pack_half2(s2, s3);
            }

            // ---- dV += P^T dO and dK += dS^T Q : 16 keys x 64 dims each, reduced over the 32 queries ----
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    // B operands are dO and Q, stored [query][dim]: contiguous along the OUTPUT dim -> .trans ldmatrix.
                    uint32_t g_ptr = swz_ptr(sG + read * TILE_ELES, (k << 4) + (lane & 15), (n << 3), BN);
                    ld_matrix_x2_trans(rB, g_ptr);

                    mma(rP[k], rB, acc_v[n * 4]);

                    uint32_t q_ptr = swz_ptr(sQ + read * TILE_ELES, (k << 4) + (lane & 15), (n << 3), BN);
                    ld_matrix_x2_trans(rB, q_ptr);

                    mma(rS[k], rB, acc_k[n * 4]);
                }
            }
        }

        if (has_next) {
            read ^= 1; wait_group<0>(); __syncthreads();
        }
    }

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int c0 = (n << 3) + ((lane & 3) << 1);

        *reinterpret_cast<half2*>(gdK + key_a * row_stride + c0) = __floats2half2_rn(acc_k[n * 4],     acc_k[n * 4 + 1]);
        *reinterpret_cast<half2*>(gdK + key_b * row_stride + c0) = __floats2half2_rn(acc_k[n * 4 + 2], acc_k[n * 4 + 3]);
        *reinterpret_cast<half2*>(gdV + key_a * row_stride + c0) = __floats2half2_rn(acc_v[n * 4],     acc_v[n * 4 + 1]);
        *reinterpret_cast<half2*>(gdV + key_b * row_stride + c0) = __floats2half2_rn(acc_v[n * 4 + 2], acc_v[n * 4 + 3]);
    }
}

// qkv [B*T, 3*H*BN], out / d_out [B*T, H*BN], lse / row_dot [B, H, T]  ->  d_qkv [B*T, 3*H*BN] = dQ | dK | dV.
// row_dot is scratch. The q kernel fills it and the kv kernel reads it; both go on the same
// stream, so they run in that order.
cudaError_t attention_bwd_launcher(const half* qkv, const half* out, const half* d_out, const float* lse, half* d_qkv, float* row_dot,
    const int B, const int T, const int H, cudaStream_t stream = 0) {
    if ((B < 1) || (H < 1) || (T < BM) || (T % BM != 0)) { return cudaErrorInvalidValue; }

    dim3 grid(T / BM, H, B);

    attention_bwd_q<<<grid, 256, 0, stream>>>(qkv, out, d_out, lse, d_qkv, row_dot, T, H);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { return err; }

    attention_bwd_kv<<<grid, 256, 0, stream>>>(qkv, d_out, lse, row_dot, d_qkv, T, H);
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

    const int d = BN;
    int bad = 0;

    // -----------------------------------------------------------------------------------
    // Correctness, on a size the CPU can do in full: every element of dQ, dK and dV of every
    // head is compared with a double-precision reference that follows the formulas at the top
    // of this file literally (it sums a_i over the keys instead of using dO . O).
    // -----------------------------------------------------------------------------------
    {
        const int B = 2, T = 1024, H = 3;
        const int D = H * d;
        const size_t rows = (size_t)B * T;

        half* h_qkv  = (half*)malloc(sizeof(half) * rows * 3 * D);
        half* h_out  = (half*)malloc(sizeof(half) * rows * D);
        half* h_dout = (half*)malloc(sizeof(half) * rows * D);
        half* h_dqkv = (half*)malloc(sizeof(half) * rows * 3 * D);
        float* h_lse = (float*)malloc(sizeof(float) * B * H * T);
        double* ref  = (double*)calloc(rows * 3 * D, sizeof(double));   // dQ | dK | dV, same layout as d_qkv

        uint32_t seed = 12345u;
        for (size_t i = 0; i < rows * 3 * D; ++i) { seed = seed * 1664525u + 1013904223u; h_qkv[i]  = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }
        for (size_t i = 0; i < rows * D; ++i)     { seed = seed * 1664525u + 1013904223u; h_dout[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }

        const double scale = 1.0 / sqrt((double)d);
        double* p  = (double*)malloc(sizeof(double) * T);
        double* dp = (double*)malloc(sizeof(double) * T);

        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < T; ++i) {
                    const half* q_row = h_qkv + ((size_t)b * T + i) * 3 * D + h * d;
                    const half* g_row = h_dout + ((size_t)b * T + i) * D + h * d;

                    // Forward for this row: P, lse, O.
                    double row_max = -1e300;
                    for (int j = 0; j <= i; ++j) {
                        const half* k_row = h_qkv + ((size_t)b * T + j) * 3 * D + D + h * d;
                        double s = 0.0;
                        for (int x = 0; x < d; ++x) { s += (double)__half2float(q_row[x]) * (double)__half2float(k_row[x]); }
                        p[j] = s * scale;
                        if (p[j] > row_max) { row_max = p[j]; }
                    }
                    double row_sum = 0.0;
                    for (int j = 0; j <= i; ++j) { p[j] = exp(p[j] - row_max); row_sum += p[j]; }
                    for (int j = 0; j <= i; ++j) { p[j] /= row_sum; }
                    h_lse[((size_t)b * H + h) * T + i] = (float)(row_max + log(row_sum));

                    double o[BN] = {0.0};
                    double a = 0.0;
                    for (int j = 0; j <= i; ++j) {
                        const half* v_row = h_qkv + ((size_t)b * T + j) * 3 * D + 2 * D + h * d;
                        double t = 0.0;
                        for (int x = 0; x < d; ++x) {
                            const double v = (double)__half2float(v_row[x]);
                            o[x] += p[j] * v;
                            t += (double)__half2float(g_row[x]) * v;
                        }
                        dp[j] = t;            // dP_ij = dO_i . V_j
                        a += p[j] * t;        // a_i = sum_j P_ij dP_ij
                    }
                    for (int x = 0; x < d; ++x) { h_out[((size_t)b * T + i) * D + h * d + x] = __float2half((float)o[x]); }

                    // Backward for this row.
                    double* dq = ref + ((size_t)b * T + i) * 3 * D + h * d;
                    for (int j = 0; j <= i; ++j) {
                        const half* k_row = h_qkv + ((size_t)b * T + j) * 3 * D + D + h * d;
                        double* dk = ref + ((size_t)b * T + j) * 3 * D + D + h * d;
                        double* dv = dk + D;
                        const double ds = p[j] * (dp[j] - a) * scale;   // already carries the 1 / sqrt(d)
                        for (int x = 0; x < d; ++x) {
                            dq[x] += ds * (double)__half2float(k_row[x]);
                            dk[x] += ds * (double)__half2float(q_row[x]);
                            dv[x] += p[j] * (double)__half2float(g_row[x]);
                        }
                    }
                }
            }
        }
        free(p); free(dp);

        half *d_qkv, *d_out, *d_dout, *d_dqkv; float *d_lse, *d_dot;
        CUDA_CHECK(cudaMalloc(&d_qkv,  sizeof(half) * rows * 3 * D));
        CUDA_CHECK(cudaMalloc(&d_out,  sizeof(half) * rows * D));
        CUDA_CHECK(cudaMalloc(&d_dout, sizeof(half) * rows * D));
        CUDA_CHECK(cudaMalloc(&d_dqkv, sizeof(half) * rows * 3 * D));
        CUDA_CHECK(cudaMalloc(&d_lse,  sizeof(float) * B * H * T));
        CUDA_CHECK(cudaMalloc(&d_dot,  sizeof(float) * B * H * T));

        CUDA_CHECK(cudaMemcpy(d_qkv,  h_qkv,  sizeof(half) * rows * 3 * D, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out,  h_out,  sizeof(half) * rows * D,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dout, h_dout, sizeof(half) * rows * D,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lse,  h_lse,  sizeof(float) * B * H * T,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_dqkv, 0, sizeof(half) * rows * 3 * D));

        CUDA_CHECK(attention_bwd_launcher(d_qkv, d_out, d_dout, d_lse, d_dqkv, d_dot, B, T, H));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_dqkv, d_dqkv, sizeof(half) * rows * 3 * D, cudaMemcpyDeviceToHost));

        // Per part: the tolerance is relative to the element plus a small fraction of the part's
        // rms, since many entries are sums that nearly cancel.
        const char* names[3] = {"dQ", "dK", "dV"};
        for (int part = 0; part < 3; ++part) {
            double sq = 0.0;
            for (size_t r = 0; r < rows; ++r) {
                for (int c = 0; c < D; ++c) { const double v = ref[r * 3 * D + part * D + c]; sq += v * v; }
            }
            const double rms = sqrt(sq / ((double)rows * D));

            long bad_part = 0;
            double max_err = 0.0;
            for (size_t r = 0; r < rows; ++r) {
                for (int c = 0; c < D; ++c) {
                    const size_t idx = r * 3 * D + part * D + c;
                    const double got = (double)__half2float(h_dqkv[idx]);
                    const double err = fabs(got - ref[idx]);
                    if (err > max_err) { max_err = err; }
                    if (!(err <= 1e-2 * fabs(ref[idx]) + 1e-2 * rms)) {
                        if (bad_part < 4) { printf("MISMATCH %s[row %zu][col %d]: got %f, expected %f\n", names[part], r, c, got, ref[idx]); }
                        ++bad_part;
                    }
                }
            }
            printf("%s: %zu / %zu entries OK, rms %.5f, max abs error %.6f\n", names[part], rows * D - bad_part, rows * D, rms, max_err);
            bad += (bad_part != 0);
        }

        free(h_qkv); free(h_out); free(h_dout); free(h_dqkv); free(h_lse); free(ref);
        CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_dout));
        CUDA_CHECK(cudaFree(d_dqkv)); CUDA_CHECK(cudaFree(d_lse)); CUDA_CHECK(cudaFree(d_dot));
    }

    // -----------------------------------------------------------------------------------
    // Timing, on the size forward/attention.cu is timed at. The values are random (O and lse do
    // not belong to these Q, K, V), which changes the numbers that come out but not the work.
    // -----------------------------------------------------------------------------------
    {
        const int B = 7, T = 1024, H = 12;
        const int D = H * d;
        const size_t rows = (size_t)B * T;

        const int grid = (T / BM) * H * B;
        {
            int dev = 0, per_sm_q = 0, per_sm_kv = 0;
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDevice(&dev));
            CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_q,  attention_bwd_q,  256, 0));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_kv, attention_bwd_kv, 256, 0));
            printf("occupancy: q kernel %d blocks/SM, kv kernel %d blocks/SM, %d SMs; grid = %d blocks each\n",
                   per_sm_q, per_sm_kv, prop.multiProcessorCount, grid);
        }

        half* h_buf = (half*)malloc(sizeof(half) * rows * 3 * D);
        uint32_t seed = 999u;
        for (size_t i = 0; i < rows * 3 * D; ++i) { seed = seed * 1664525u + 1013904223u; h_buf[i] = __float2half((float)(seed >> 8) / 8388608.0f - 1.0f); }

        half *d_qkv, *d_out, *d_dout, *d_dqkv; float *d_lse, *d_dot;
        CUDA_CHECK(cudaMalloc(&d_qkv,  sizeof(half) * rows * 3 * D));
        CUDA_CHECK(cudaMalloc(&d_out,  sizeof(half) * rows * D));
        CUDA_CHECK(cudaMalloc(&d_dout, sizeof(half) * rows * D));
        CUDA_CHECK(cudaMalloc(&d_dqkv, sizeof(half) * rows * 3 * D));
        CUDA_CHECK(cudaMalloc(&d_lse,  sizeof(float) * B * H * T));
        CUDA_CHECK(cudaMalloc(&d_dot,  sizeof(float) * B * H * T));

        CUDA_CHECK(cudaMemcpy(d_qkv,  h_buf, sizeof(half) * rows * 3 * D, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out,  h_buf, sizeof(half) * rows * D,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dout, h_buf + rows * D, sizeof(half) * rows * D, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_lse, 0, sizeof(float) * B * H * T));

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Warm-up (untimed): first launches pay for module load, clock ramp-up, etc.
        const int WARMUP = 50;
        for (int i = 0; i < WARMUP; ++i) {
            CUDA_CHECK(attention_bwd_launcher(d_qkv, d_out, d_dout, d_lse, d_dqkv, d_dot, B, T, H));
        }

        const int RUNS = 50;
        float total_ms = 0.0f;
        dim3 grid3(T / BM, H, B);

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < RUNS; ++i) { CUDA_CHECK(attention_bwd_launcher(d_qkv, d_out, d_dout, d_lse, d_dqkv, d_dot, B, T, H)); }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        printf("attention backward B=%d T=%d H=%d d=%d: %.4f ms per run (%d runs)\n", B, T, H, d, total_ms / RUNS, RUNS);

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < RUNS; ++i) { attention_bwd_q<<<grid3, 256>>>(d_qkv, d_out, d_dout, d_lse, d_dqkv, d_dot, T, H); }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        printf("    q kernel  (dQ):     %.4f ms\n", total_ms / RUNS);

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < RUNS; ++i) { attention_bwd_kv<<<grid3, 256>>>(d_qkv, d_dout, d_lse, d_dot, d_dqkv, T, H); }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        printf("    kv kernel (dK, dV): %.4f ms\n", total_ms / RUNS);

        // Final run: the only one the profiler sees.
        CUDA_CHECK(cudaProfilerStart());
        CUDA_CHECK(attention_bwd_launcher(d_qkv, d_out, d_dout, d_lse, d_dqkv, d_dot, B, T, H));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());

        free(h_buf);
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(d_qkv)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_dout));
        CUDA_CHECK(cudaFree(d_dqkv)); CUDA_CHECK(cudaFree(d_lse)); CUDA_CHECK(cudaFree(d_dot));
    }

    return bad == 0 ? 0 : 1;
}
