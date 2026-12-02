// TRAINING: the whole training process in one file.
//
//     1. one transformer block, forward and backward              (first section)
//     2. the model: embedding, L blocks, final LayerNorm, tied head, loss, backward, AdamW
//     3. main(): GPT-2 medium trained on one fixed batch
//
// The kernels themselves stay in forward/, backward/, loss/ and optim/; this file is everything
// that calls them. inference.cu and the tests include this file for the model (they define
// GPT2_NO_MAIN so its main() is left out).
//
// Build (from a shell with cl.exe on PATH):
//     nvcc -O3 -arch=sm_86 -o training.exe training.cu
//
// =======================================================================================
// 1. ONE TRANSFORMER BLOCK
// =======================================================================================
//// A block OWNS two LayerNorms (LN1 before attention, LN2 before the MLP), but the kernels fuse a
// residual add with the LayerNorm that FOLLOWS it, so the work is cut one LayerNorm later than
// the ownership:
//
//   forward, given X0 and A = LN1(X0) (made by whoever produced X0):
//     QKV      = A  Wqkv + bqkv      [N, 3D]      forward/matmul  + bias
//     O, lse   = attention(QKV)      [N, D]       forward/attention
//     U        = O  Wo + bo          [N, D]       forward/matmul  + bias
//     X1       = X0 + U,  Mn = LN2(X1)            forward/residual_layernorm_fwd
//     G, gelu' = gelu(Mn W1 + b1)    [N, F]       forward/matmul  + bias + GELU
//     R        = G  W2 + b2          [N, D]       forward/matmul  + bias
//     X2       = X1 + R,  Y  = LN3(X2)            forward/residual_layernorm_fwd
//   LN3 is not this block's: it is the NEXT block's LN1 (so Y is the next block's A), or the
//   model's final LayerNorm.
//
//   backward, given dX2 in the residual-gradient buffer (LN3's backward is the caller's job):
//     everything back to dX0, including this block's own LN1, plus the gradient of every
//     parameter the block owns.

#ifndef GPT2_TRAINING_CU
#define GPT2_TRAINING_CU

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Every kernel file is a complete program of its own: it has its own tile constants (BM, BK, BN
// mean different things in the GEMM and in attention), its own copies of the PTX wrappers, and
// most have a main(). Putting each in a namespace lets them all live in one file unchanged.
// The system headers above are already included, so the #includes inside the files do nothing here.
namespace fwd_gemm  {
#include "forward/matmul.cu"
}
namespace fwd_attn  {
#include "forward/attention.cu"
}
namespace fwd_ln    {
#include "forward/layernorm_2d_fwd.cu"
}
namespace fwd_resln {
#include "forward/residual_layernorm_fwd.cu"
}
namespace bwd_inp   {
#include "backward/matmul_bwd_inp.cu"
}
namespace bwd_w     {
#include "backward/matmul_bwd_weight.cu"
}
namespace bwd_bias  {
#include "backward/bias_bwd.cu"
}
namespace bwd_ln    {
#include "backward/layernorm_2d_bwd.cu"
}
namespace bwd_attn  {
#include "backward/attention_bwd.cu"
}

#define CK(call)                                                                                \
    do {                                                                                        \
        cudaError_t err_ = (call);                                                              \
        if (err_ != cudaSuccess) {                                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)


// ---------------------------------------------------------------------------------------
// Buffers of one block. All device pointers.
// ---------------------------------------------------------------------------------------

struct BlockParams {
    half *phi1, *beta1;     // [D]         LN1 scale / shift
    half *Wqkv, *bqkv;      // [D, 3D], [3D]
    half *Wo,   *bo;        // [D, D],  [D]
    half *phi2, *beta2;     // [D]         LN2
    half *W1,   *b1;        // [D, F],  [F]
    half *W2,   *b2;        // [F, D],  [D]
    half *phi3, *beta3;     // [D]         NOT owned: the LayerNorm that follows the block (next block's phi1 / beta1, or the final one)
};

// What the forward reads and writes.
struct BlockActs {
    half *A;        float *mu1, *rs1;   // [N, D], [N], [N]     INPUT: LN1(X0) and its row statistics
    half *QKV;                          // [N, 3D]
    half *O;        float *lse;         // [N, D], [B, H, T]
    half *U;                            // [N, D]   temporary: the backward never reads it
    half *X1, *Mn;  float *mu2, *rs2;   // [N, D], [N, D]
    half *G, *dgelu;                    // [N, F], [N, F]
    half *R;                            // [N, D]   temporary: the backward never reads it (may be the same buffer as U)
    half *X2;                           // [N, D]   the block's output = the next block's X0
    half *Y;        float *mu3, *rs3;   // [N, D]   LN3(X2) = the next block's A, mu1, rs1
};

// Gradients of the parameters the block owns: float, same shapes as the parameters.
struct BlockGrads {
    float *dphi1, *dbeta1, *dWqkv, *dbqkv, *dWo, *dbo, *dphi2, *dbeta2, *dW1, *db1, *dW2, *db2;
};

// Activation gradients: half. dres is the residual-gradient buffer: dX2 on entry, dX0 on exit.
// One set serves every block of a model, because a block's backward ends with all streams joined.
struct BlockScratch {
    half *dres;         // [N, D]
    half *dZ;           // [N, F]
    half *dMn;          // [N, D]
    half *dO;           // [N, D]
    half *dQKV;         // [N, 3D]
    half *dA;           // [N, D]
    float *row_dot;     // [B, H, T]
};


// ---------------------------------------------------------------------------------------
// The block
// ---------------------------------------------------------------------------------------

// The streams one block runs on.
//
// The forward is a pure chain: every kernel needs the one before it, so it all goes on `main`.
//
// The backward is a chain with side branches. The chain is the activation gradient: each layer's
// input gradient is the next layer's output gradient. Hanging off every link are that layer's
// PARAMETER gradients (dW, db, dphi / dbeta), which nothing downstream ever reads. So:
//     main     the input gradients, in order. Everything else waits on this, so it gets the
//              highest stream priority.
//     weight   the dW GEMMs
//     bias     the db column sums
//     ln       the LayerNorm dphi / dbeta sums
// A side kernel starts as soon as the main-stream kernel that produces its input has finished,
// and then runs alongside whatever main is doing next.
//
// Events carry the "has finished" between streams. An event is recorded into a stream's queue,
// and cudaStreamWaitEvent(other, event) makes `other` hold its next kernels until that point of
// the queue has been reached. A wait refers to the most recent record at the moment the wait is
// issued, so one event per stream is enough: re-recording it later does not disturb earlier waits.
//
// Passing the same stream four times gives the plain serial order.
struct BlockStreams {
    cudaStream_t main, weight, bias, ln;
    cudaEvent_t on_main;      // "the activation gradient main just produced is ready"
    cudaEvent_t on_weight;    // "the dW that reads the residual-gradient buffer is done"
    cudaEvent_t on_bias;      // "the db that reads the residual-gradient buffer is done"
    cudaEvent_t on_ln;        // only used for the join
};

// a.A, a.mu1, a.rs1 must already hold LN1(X0). Writes everything else in `a`, ending with
// X2 and Y = LN3(X2).
void block_forward(const BlockParams& p, const half* X0, BlockActs& a, const BlockStreams& st, const int B, const int T, const int H, const int D, const int F) {
    const int N = B * T;

    CK(fwd_gemm::gemm_bias_launcher(a.A, p.Wqkv, p.bqkv, a.QKV, N, D, 3 * D, st.main));
    CK(fwd_attn::attention_launcher(a.QKV, a.O, a.lse, B, T, H, st.main));
    CK(fwd_gemm::gemm_bias_launcher(a.O, p.Wo, p.bo, a.U, N, D, D, st.main));

    fwd_resln::residual_layernorm_fwd_launcher(X0, a.U, p.phi2, p.beta2, a.X1, a.Mn, a.mu2, a.rs2, N, D, st.main);

    CK(fwd_gemm::gemm_bias_gelu_launcher(a.Mn, p.W1, p.b1, a.G, a.dgelu, N, D, F, st.main));
    CK(fwd_gemm::gemm_bias_launcher(a.G, p.W2, p.b2, a.R, N, F, D, st.main));

    fwd_resln::residual_layernorm_fwd_launcher(a.X1, a.R, p.phi3, p.beta3, a.X2, a.Y, a.mu3, a.rs3, N, D, st.main);

    CK(cudaGetLastError());
}

// On entry s.dres must hold dX2, written by something queued on st.main (the backward of LN3).
// When everything queued here has run, s.dres holds dX0.
//
// Two kinds of dependency are expressed with events:
//   1. A side kernel reads something main produced            -> the side stream waits on on_main.
//   2. Main is about to CHANGE something a side kernel reads  -> main waits on that side stream.
//      This only happens to s.dres: the two accumulating LayerNorm backwards add into it, while
//      the dW / db of the projection before them are still entitled to the old contents.
// The function ends with main waiting on all three side streams, so whatever is queued on main
// next (the next block's backward, the optimiser) may reuse the scratch buffers and read every
// gradient.
void block_backward(const BlockParams& p, const half* X0, const BlockActs& a, BlockGrads& g, BlockScratch& s, const BlockStreams& st,
    const int B, const int T, const int H, const int D, const int F) {
    const int N = B * T;

    // dX2 is whatever main has queued so far.
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- MLP projection R = G W2 + b2.  X2 = X1 + R, so dR is dres itself ----
    CK(cudaStreamWaitEvent(st.weight, st.on_main, 0));
    CK(bwd_w::gemm_bwd_weight_launcher(a.G, s.dres, g.dW2, F, N, D, st.weight));
    CK(cudaEventRecord(st.on_weight, st.weight));

    CK(cudaStreamWaitEvent(st.bias, st.on_main, 0));
    CK(bwd_bias::bias_bwd_launcher(s.dres, g.db2, N, D, st.bias));
    CK(cudaEventRecord(st.on_bias, st.bias));

    CK(bwd_inp::gemm_bwd_inp_dgelu_launcher(s.dres, p.W2, a.dgelu, s.dZ, N, D, F, st.main));     // dG * gelu' = dZ
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- MLP up-projection Z = Mn W1 + b1 ----
    CK(cudaStreamWaitEvent(st.weight, st.on_main, 0));
    CK(bwd_w::gemm_bwd_weight_launcher(a.Mn, s.dZ, g.dW1, D, N, F, st.weight));

    CK(cudaStreamWaitEvent(st.bias, st.on_main, 0));
    CK(bwd_bias::bias_bwd_launcher(s.dZ, g.db1, N, F, st.bias));

    CK(bwd_inp::gemm_bwd_inp_launcher(s.dZ, p.W1, s.dMn, N, F, D, st.main));
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- LN2, adding into the residual gradient.  dres = dX1 ----
    CK(cudaStreamWaitEvent(st.ln, st.on_main, 0));
    bwd_ln::layernorm_2d_bwd_phi_beta_launcher(a.X1, s.dMn, a.mu2, a.rs2, g.dphi2, g.dbeta2, N, D, st.ln);

    // dres is about to change: dW2 and db2 (the records above) must be done with dX2.
    CK(cudaStreamWaitEvent(st.main, st.on_weight, 0));
    CK(cudaStreamWaitEvent(st.main, st.on_bias, 0));
    bwd_ln::layernorm2d_bwd_inp_accum_launcher(a.X1, s.dMn, p.phi2, a.mu2, a.rs2, s.dres, N, D, st.main);
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- attention projection U = O Wo + bo.  X1 = X0 + U, so dU is dres itself ----
    CK(cudaStreamWaitEvent(st.weight, st.on_main, 0));
    CK(bwd_w::gemm_bwd_weight_launcher(a.O, s.dres, g.dWo, D, N, D, st.weight));
    CK(cudaEventRecord(st.on_weight, st.weight));

    CK(cudaStreamWaitEvent(st.bias, st.on_main, 0));
    CK(bwd_bias::bias_bwd_launcher(s.dres, g.dbo, N, D, st.bias));
    CK(cudaEventRecord(st.on_bias, st.bias));

    CK(bwd_inp::gemm_bwd_inp_launcher(s.dres, p.Wo, s.dO, N, D, D, st.main));

    // ---- attention: dO -> dQ | dK | dV ----
    CK(bwd_attn::attention_bwd_launcher(a.QKV, a.O, s.dO, a.lse, s.dQKV, s.row_dot, B, T, H, st.main));
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- QKV linear QKV = A Wqkv + bqkv ----
    CK(cudaStreamWaitEvent(st.weight, st.on_main, 0));
    CK(bwd_w::gemm_bwd_weight_launcher(a.A, s.dQKV, g.dWqkv, D, N, 3 * D, st.weight));

    CK(cudaStreamWaitEvent(st.bias, st.on_main, 0));
    CK(bwd_bias::bias_bwd_launcher(s.dQKV, g.dbqkv, N, 3 * D, st.bias));

    CK(bwd_inp::gemm_bwd_inp_launcher(s.dQKV, p.Wqkv, s.dA, N, 3 * D, D, st.main));
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- LN1, adding into the residual gradient.  dres = dX0 ----
    CK(cudaStreamWaitEvent(st.ln, st.on_main, 0));
    bwd_ln::layernorm_2d_bwd_phi_beta_launcher(X0, s.dA, a.mu1, a.rs1, g.dphi1, g.dbeta1, N, D, st.ln);

    // dres is about to change: dWo and dbo must be done with dX1.
    CK(cudaStreamWaitEvent(st.main, st.on_weight, 0));
    CK(cudaStreamWaitEvent(st.main, st.on_bias, 0));
    bwd_ln::layernorm2d_bwd_inp_accum_launcher(X0, s.dA, p.phi1, a.mu1, a.rs1, s.dres, N, D, st.main);

    // ---- join: main does not move on until every side stream has drained ----
    CK(cudaEventRecord(st.on_weight, st.weight));
    CK(cudaEventRecord(st.on_bias, st.bias));
    CK(cudaEventRecord(st.on_ln, st.ln));
    CK(cudaStreamWaitEvent(st.main, st.on_weight, 0));
    CK(cudaStreamWaitEvent(st.main, st.on_bias, 0));
    CK(cudaStreamWaitEvent(st.main, st.on_ln, 0));

    CK(cudaGetLastError());
}

// Four streams (main with the highest priority) or, with multi = false, one stream used four times.
BlockStreams make_streams(const bool multi) {
    BlockStreams st;

    if (multi) {
        // Lower number = higher priority in CUDA.
        int prio_low = 0, prio_high = 0;
        CK(cudaDeviceGetStreamPriorityRange(&prio_low, &prio_high));
        CK(cudaStreamCreateWithPriority(&st.main,   cudaStreamNonBlocking, prio_high));
        CK(cudaStreamCreateWithPriority(&st.weight, cudaStreamNonBlocking, prio_low));
        CK(cudaStreamCreateWithPriority(&st.bias,   cudaStreamNonBlocking, prio_low));
        CK(cudaStreamCreateWithPriority(&st.ln,     cudaStreamNonBlocking, prio_low));
    } else {
        CK(cudaStreamCreateWithFlags(&st.main, cudaStreamNonBlocking));
        st.weight = st.main; st.bias = st.main; st.ln = st.main;
    }

    CK(cudaEventCreateWithFlags(&st.on_main,   cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&st.on_weight, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&st.on_bias,   cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&st.on_ln,     cudaEventDisableTiming));
    return st;
}


// =======================================================================================
// 2. THE MODEL
// =======================================================================================
//
// The whole model: embedding, L transformer blocks (section 1), final LayerNorm, head, loss,
// backward and the AdamW step.
//
//     X_0      = wte[tokens] + wpe[position]            forward/embedding_fwd
//     A_0      = LN1_0(X_0)                             forward/layernorm_2d_fwd
//     for l = 0 .. L-1:   X_{l+1}, A_{l+1} = block_l(X_l, A_l)        section 1
//                         (A_L = LNf(X_L): the last block's trailing LayerNorm is the final one)
//     logits   = A_L wte^T              [N, Vp]         backward/matmul_bwd_inp   (it computes "A W^T")
//     loss, dLogits                                     loss/cross_entropy        (in place)
//
// The head is TIED to the token table: there is no separate head weight, the logits are the
// final activations multiplied by the transposed table. So the three head products are GEMMs
// that already exist, with wte [Vp, D] playing W:
//     logits = Y wte^T          = gemm_bwd_inp     (the shape of "dX = dY W^T")
//     dY     = dLogits wte      = gemm             (the plain forward GEMM)
//     dwte   = dLogits^T Y      = gemm_bwd_weight
// and the table's gradient gets a second contribution from the embedding lookup (a scatter-add).
//
// The vocabulary is padded from V to Vp (a multiple of 128, 50257 -> 50304) so the GEMMs tile it.
// The padded rows of wte are zero and stay zero: the loss gives their logits a zero gradient.
//
// Parameters live in one flat "arena" per kind (half weights, float master weights, gradient,
// Adam m, Adam v), all with the same layout, so the optimiser is two launches over flat arrays:
//     [ wte | wpe | per block: Wqkv Wo W1 W2 ]  [ per block: phi1 beta1 bqkv bo phi2 beta2 b1 b2 | phif betaf ]
//       weight decay                              no weight decay
// Everything a kernel points at inside an arena starts on a 16-byte boundary, because every
// tensor's size is a multiple of 8 elements.

namespace fwd_emb   {
#include "forward/embedding_fwd.cu"
}
namespace bwd_emb   {
#include "backward/embedding_bwd.cu"
}
namespace loss_ce   {
#include "loss/cross_entropy.cu"
}
namespace opt_adamw {
#include "optim/adamw.cu"
}
namespace opt_init  {
#include "optim/init.cu"
}

struct ModelConfig {
    int L;          // blocks
    int H;          // heads
    int D;          // model width (1024: the LayerNorm kernels are written for it)
    int F;          // MLP width, 4 D
    int V;          // real vocabulary
    int Vp;         // padded vocabulary, a multiple of 128
    int Tmax;       // rows of the position table
};

// Where each of a block's tensors starts in the arenas (in elements).
struct BlockOffsets { size_t phi1, beta1, Wqkv, bqkv, Wo, bo, phi2, beta2, W1, b1, W2, b2; };

struct Model {
    ModelConfig cfg;

    size_t n_params;        // elements in each arena
    size_t n_decay;         // the first n_decay of them get weight decay

    half*   w16;            // what the forward and backward read
    float*  w32;            // master weights
    float*  grad;           // gradient (times the loss scale)
    float*  m;              // Adam first moment
    float*  v;              // Adam second moment
    double* sumsq;          // [1] sum of grad^2, device side

    size_t o_wte, o_wpe, o_phif, o_betaf;
    std::vector<BlockOffsets> off;

    // Views into w16 / grad.
    half  *wte, *wpe, *phif, *betaf;
    float *dwte, *dwpe, *dphif, *dbetaf;
    std::vector<BlockParams> bp;
    std::vector<BlockGrads>  bg;

    int step;               // AdamW steps taken
};

// Activations and scratch for one batch shape [B, T].
struct ModelActs {
    int B, T, N;

    int *tokens, *targets;          // [N]
    half* X0;                       // [N, D]
    std::vector<BlockActs> a;       // per block: everything its backward reads
    half* XL;                       // = a[L-1].X2, the input of the final LayerNorm
    half* Yf;   float *muf, *rsf;   // = a[L-1].Y, mu3, rs3: the final LayerNorm's output
    half* branch;                   // [N, D]   U and R of every block (never read by a backward)
    half* logits;                   // [N, Vp]  logits, then dLogits
    float* row_loss;                // [N]
    half* dYf;                      // [N, D]   gradient at the final LayerNorm's output
    BlockScratch s;                 // one set for all blocks

    std::vector<void*> owned;
};

struct AdamW { float lr, beta1, beta2, eps, wd, max_norm; };


// ---------------------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------------------

static void* dev_zeros(const size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemset(d, 0, bytes));
    return d;
}

// training = false leaves out the gradient and the two Adam moments (three quarters of the
// memory): the model can then only run forward. The float master weights are still made, because
// initialisation writes them; model_free_master drops them once the half copy exists.
Model model_create(const ModelConfig& cfg, const bool training = true) {
    const int L = cfg.L, D = cfg.D, F = cfg.F;

    if ((D != 1024) || (D / cfg.H != 64) || (D % cfg.H != 0) || (F % 128 != 0) || (cfg.Vp % 128 != 0) || (cfg.V > cfg.Vp)) {
        fprintf(stderr, "model_create: unsupported configuration\n");
        exit(1);
    }

    Model mdl;
    mdl.cfg = cfg;
    mdl.step = 0;
    mdl.off.resize(L);
    mdl.bp.resize(L);
    mdl.bg.resize(L);

    // ---- layout: decayed tensors first ----
    size_t o = 0;
    mdl.o_wte = o;  o += (size_t)cfg.Vp * D;
    mdl.o_wpe = o;  o += (size_t)cfg.Tmax * D;
    for (int l = 0; l < L; ++l) {
        mdl.off[l].Wqkv = o;  o += (size_t)D * 3 * D;
        mdl.off[l].Wo   = o;  o += (size_t)D * D;
        mdl.off[l].W1   = o;  o += (size_t)D * F;
        mdl.off[l].W2   = o;  o += (size_t)F * D;
    }
    mdl.n_decay = o;
    for (int l = 0; l < L; ++l) {
        mdl.off[l].phi1 = o;  o += D;
        mdl.off[l].beta1 = o; o += D;
        mdl.off[l].bqkv = o;  o += 3 * D;
        mdl.off[l].bo   = o;  o += D;
        mdl.off[l].phi2 = o;  o += D;
        mdl.off[l].beta2 = o; o += D;
        mdl.off[l].b1   = o;  o += F;
        mdl.off[l].b2   = o;  o += D;
    }
    mdl.o_phif = o;   o += D;
    mdl.o_betaf = o;  o += D;
    mdl.n_params = o;

    mdl.w16   = static_cast<half*>(dev_zeros(sizeof(half) * o));
    mdl.w32   = static_cast<float*>(dev_zeros(sizeof(float) * o));
    mdl.grad  = training ? static_cast<float*>(dev_zeros(sizeof(float) * o)) : nullptr;
    mdl.m     = training ? static_cast<float*>(dev_zeros(sizeof(float) * o)) : nullptr;
    mdl.v     = training ? static_cast<float*>(dev_zeros(sizeof(float) * o)) : nullptr;
    mdl.sumsq = static_cast<double*>(dev_zeros(sizeof(double)));

    // ---- views (the gradient views mean nothing when there is no gradient arena) ----
    mdl.wte = mdl.w16 + mdl.o_wte;      mdl.dwte = mdl.grad + mdl.o_wte;
    mdl.wpe = mdl.w16 + mdl.o_wpe;      mdl.dwpe = mdl.grad + mdl.o_wpe;
    mdl.phif = mdl.w16 + mdl.o_phif;    mdl.dphif = mdl.grad + mdl.o_phif;
    mdl.betaf = mdl.w16 + mdl.o_betaf;  mdl.dbetaf = mdl.grad + mdl.o_betaf;

    for (int l = 0; l < L; ++l) {
        const BlockOffsets& f = mdl.off[l];
        BlockParams& p = mdl.bp[l];
        BlockGrads& g = mdl.bg[l];

        p.phi1 = mdl.w16 + f.phi1;  p.beta1 = mdl.w16 + f.beta1;    g.dphi1 = mdl.grad + f.phi1;  g.dbeta1 = mdl.grad + f.beta1;
        p.Wqkv = mdl.w16 + f.Wqkv;  p.bqkv  = mdl.w16 + f.bqkv;     g.dWqkv = mdl.grad + f.Wqkv;  g.dbqkv  = mdl.grad + f.bqkv;
        p.Wo   = mdl.w16 + f.Wo;    p.bo    = mdl.w16 + f.bo;       g.dWo   = mdl.grad + f.Wo;    g.dbo    = mdl.grad + f.bo;
        p.phi2 = mdl.w16 + f.phi2;  p.beta2 = mdl.w16 + f.beta2;    g.dphi2 = mdl.grad + f.phi2;  g.dbeta2 = mdl.grad + f.beta2;
        p.W1   = mdl.w16 + f.W1;    p.b1    = mdl.w16 + f.b1;       g.dW1   = mdl.grad + f.W1;    g.db1    = mdl.grad + f.b1;
        p.W2   = mdl.w16 + f.W2;    p.b2    = mdl.w16 + f.b2;       g.dW2   = mdl.grad + f.W2;    g.db2    = mdl.grad + f.b2;
    }

    // The LayerNorm after block l is block l+1's first one, or the final one.
    for (int l = 0; l < L; ++l) {
        mdl.bp[l].phi3  = (l + 1 < L) ? mdl.bp[l + 1].phi1  : mdl.phif;
        mdl.bp[l].beta3 = (l + 1 < L) ? mdl.bp[l + 1].beta1 : mdl.betaf;
    }

    return mdl;
}

void model_free(Model& mdl) {
    CK(cudaFree(mdl.w16)); CK(cudaFree(mdl.w32)); CK(cudaFree(mdl.grad)); CK(cudaFree(mdl.m)); CK(cudaFree(mdl.v)); CK(cudaFree(mdl.sumsq));
}

// Inference only needs the half weights.
void model_free_master(Model& mdl) {
    CK(cudaFree(mdl.w32));
    mdl.w32 = nullptr;
}

ModelActs acts_create(const ModelConfig& cfg, const int B, const int T) {
    const int L = cfg.L, D = cfg.D, F = cfg.F, H = cfg.H;
    const int N = B * T;

    if ((T % 128 != 0) || (T > cfg.Tmax)) {
        fprintf(stderr, "acts_create: T must be a multiple of 128 and at most Tmax\n");
        exit(1);
    }

    ModelActs ac;
    ac.B = B; ac.T = T; ac.N = N;
    ac.a.resize(L);

    const size_t ND = sizeof(half) * (size_t)N * D;
    const size_t NF = sizeof(half) * (size_t)N * F;
    const size_t Nf = sizeof(float) * (size_t)N;
    const size_t BHT = sizeof(float) * (size_t)B * H * T;

    ac.owned.push_back(ac.tokens  = static_cast<int*>(dev_zeros(sizeof(int) * N)));
    ac.owned.push_back(ac.targets = static_cast<int*>(dev_zeros(sizeof(int) * N)));
    ac.owned.push_back(ac.X0      = static_cast<half*>(dev_zeros(ND)));
    ac.owned.push_back(ac.branch  = static_cast<half*>(dev_zeros(ND)));

    // LN outputs A_0 .. A_L with their statistics: A_l is block l's input, A_L the final LayerNorm's output.
    std::vector<half*> A(L + 1);
    std::vector<float*> mu(L + 1), rs(L + 1);
    for (int l = 0; l <= L; ++l) {
        ac.owned.push_back(A[l]  = static_cast<half*>(dev_zeros(ND)));
        ac.owned.push_back(mu[l] = static_cast<float*>(dev_zeros(Nf)));
        ac.owned.push_back(rs[l] = static_cast<float*>(dev_zeros(Nf)));
    }

    for (int l = 0; l < L; ++l) {
        BlockActs& a = ac.a[l];

        a.A = A[l];  a.mu1 = mu[l];  a.rs1 = rs[l];
        ac.owned.push_back(a.QKV   = static_cast<half*>(dev_zeros(3 * ND)));
        ac.owned.push_back(a.O     = static_cast<half*>(dev_zeros(ND)));
        ac.owned.push_back(a.lse   = static_cast<float*>(dev_zeros(BHT)));
        ac.owned.push_back(a.X1    = static_cast<half*>(dev_zeros(ND)));
        ac.owned.push_back(a.Mn    = static_cast<half*>(dev_zeros(ND)));
        ac.owned.push_back(a.mu2   = static_cast<float*>(dev_zeros(Nf)));
        ac.owned.push_back(a.rs2   = static_cast<float*>(dev_zeros(Nf)));
        ac.owned.push_back(a.G     = static_cast<half*>(dev_zeros(NF)));
        ac.owned.push_back(a.dgelu = static_cast<half*>(dev_zeros(NF)));
        ac.owned.push_back(a.X2    = static_cast<half*>(dev_zeros(ND)));
        a.U = ac.branch;  a.R = ac.branch;
        a.Y = A[l + 1];  a.mu3 = mu[l + 1];  a.rs3 = rs[l + 1];
    }

    ac.XL = ac.a[L - 1].X2;
    ac.Yf = A[L];  ac.muf = mu[L];  ac.rsf = rs[L];

    ac.owned.push_back(ac.logits   = static_cast<half*>(dev_zeros(sizeof(half) * (size_t)N * cfg.Vp)));
    ac.owned.push_back(ac.row_loss = static_cast<float*>(dev_zeros(Nf)));
    ac.owned.push_back(ac.dYf      = static_cast<half*>(dev_zeros(ND)));

    ac.owned.push_back(ac.s.dres    = static_cast<half*>(dev_zeros(ND)));
    ac.owned.push_back(ac.s.dZ      = static_cast<half*>(dev_zeros(NF)));
    ac.owned.push_back(ac.s.dMn     = static_cast<half*>(dev_zeros(ND)));
    ac.owned.push_back(ac.s.dO      = static_cast<half*>(dev_zeros(ND)));
    ac.owned.push_back(ac.s.dQKV    = static_cast<half*>(dev_zeros(3 * ND)));
    ac.owned.push_back(ac.s.dA      = static_cast<half*>(dev_zeros(ND)));
    ac.owned.push_back(ac.s.row_dot = static_cast<float*>(dev_zeros(BHT)));

    return ac;
}

void acts_free(ModelActs& ac) {
    for (size_t i = 0; i < ac.owned.size(); ++i) { CK(cudaFree(ac.owned[i])); }
    ac.owned.clear();
}


// ---------------------------------------------------------------------------------------
// Initialisation (GPT-2): weights N(0, 0.02), the two projections that write into the residual
// stream N(0, 0.02 / sqrt(2L)), biases and LayerNorm shifts 0, LayerNorm scales 1.
// ---------------------------------------------------------------------------------------

void model_init_gpt2(Model& mdl, const unsigned int seed) {
    const ModelConfig& c = mdl.cfg;
    const int D = c.D, F = c.F;
    const float std_w = 0.02f;
    const float std_proj = 0.02f / sqrtf(2.0f * c.L);

    CK(cudaMemset(mdl.w32, 0, sizeof(float) * mdl.n_params));
    if (mdl.m) { CK(cudaMemset(mdl.m, 0, sizeof(float) * mdl.n_params)); }
    if (mdl.v) { CK(cudaMemset(mdl.v, 0, sizeof(float) * mdl.n_params)); }
    mdl.step = 0;

    unsigned int s = seed;

    // Only the V real rows of the token table: the padded ones stay zero.
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_wte, (size_t)c.V * D, 0.0f, std_w, s++));
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_wpe, (size_t)c.Tmax * D, 0.0f, std_w, s++));

    for (int l = 0; l < c.L; ++l) {
        const BlockOffsets& f = mdl.off[l];

        CK(opt_init::init_normal_launcher(mdl.w32 + f.Wqkv, (size_t)D * 3 * D, 0.0f, std_w, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.Wo,   (size_t)D * D,     0.0f, std_proj, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.W1,   (size_t)D * F,     0.0f, std_w, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.W2,   (size_t)F * D,     0.0f, std_proj, s++));

        CK(opt_init::init_normal_launcher(mdl.w32 + f.phi1, D, 1.0f, 0.0f, 0));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.phi2, D, 1.0f, 0.0f, 0));
    }
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_phif, D, 1.0f, 0.0f, 0));

    CK(opt_init::cast_to_half_launcher(mdl.w32, mdl.w16, mdl.n_params));
    CK(cudaDeviceSynchronize());
}


// For tests: every tensor random and much larger than GPT-2's init, so attention rows and the
// output distribution are far from uniform and no parameter is a neutral 0 or 1.
void model_init_random(Model& mdl, const unsigned int seed) {
    const ModelConfig& c = mdl.cfg;
    const int D = c.D, F = c.F;

    CK(cudaMemset(mdl.w32, 0, sizeof(float) * mdl.n_params));

    unsigned int s = seed;

    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_wte, (size_t)c.V * D, 0.0f, 0.1f, s++));
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_wpe, (size_t)c.Tmax * D, 0.0f, 0.1f, s++));

    for (int l = 0; l < c.L; ++l) {
        const BlockOffsets& f = mdl.off[l];

        CK(opt_init::init_normal_launcher(mdl.w32 + f.Wqkv, (size_t)D * 3 * D, 0.0f, 0.05f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.Wo,   (size_t)D * D,     0.0f, 0.02f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.W1,   (size_t)D * F,     0.0f, 0.02f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.W2,   (size_t)F * D,     0.0f, 0.02f, s++));

        CK(opt_init::init_normal_launcher(mdl.w32 + f.phi1,  D,     1.0f, 0.2f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.beta1, D,     0.0f, 0.1f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.bqkv,  3 * D, 0.0f, 0.1f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.bo,    D,     0.0f, 0.1f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.phi2,  D,     1.0f, 0.2f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.beta2, D,     0.0f, 0.1f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.b1,    F,     0.0f, 0.1f, s++));
        CK(opt_init::init_normal_launcher(mdl.w32 + f.b2,    D,     0.0f, 0.1f, s++));
    }
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_phif,  D, 1.0f, 0.2f, s++));
    CK(opt_init::init_normal_launcher(mdl.w32 + mdl.o_betaf, D, 0.0f, 0.1f, s++));

    CK(opt_init::cast_to_half_launcher(mdl.w32, mdl.w16, mdl.n_params));
    CK(cudaDeviceSynchronize());
}


// ---------------------------------------------------------------------------------------
// Forward, loss, backward, optimiser
// ---------------------------------------------------------------------------------------

// tokens -> logits. Everything on st.main.
void model_forward(const Model& mdl, ModelActs& ac, const BlockStreams& st) {
    const ModelConfig& c = mdl.cfg;
    const int L = c.L, D = c.D;
    const int N = ac.N;

    CK(fwd_emb::embedding_fwd_launcher(ac.tokens, mdl.wte, mdl.wpe, ac.X0, N, ac.T, D, st.main));
    fwd_ln::layerNorm2d_fwd_launcher(ac.X0, mdl.bp[0].phi1, mdl.bp[0].beta1, ac.a[0].A, ac.a[0].mu1, ac.a[0].rs1, N, D, st.main);

    for (int l = 0; l < L; ++l) {
        block_forward(mdl.bp[l], (l == 0) ? ac.X0 : ac.a[l - 1].X2, ac.a[l], st, ac.B, ac.T, c.H, D, c.F);
    }

    CK(bwd_inp::gemm_bwd_inp_launcher(ac.Yf, mdl.wte, ac.logits, N, D, c.Vp, st.main));        // logits = Yf wte^T
}

// logits -> row_loss, and dLogits written over the logits. Run exactly once per forward.
void model_loss(const Model& mdl, ModelActs& ac, const BlockStreams& st, const float loss_scale) {
    CK(loss_ce::cross_entropy_launcher(ac.logits, ac.targets, ac.row_loss, ac.N, mdl.cfg.V, mdl.cfg.Vp, loss_scale / (float)ac.N, st.main));
}

// dLogits -> every parameter gradient. Ends with all streams joined on st.main.
void model_backward(Model& mdl, ModelActs& ac, const BlockStreams& st) {
    const ModelConfig& c = mdl.cfg;
    const int L = c.L, D = c.D;
    const int N = ac.N;

    // dLogits is whatever main has queued so far (the loss kernel).
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- head ----
    // First half of dwte: dLogits^T Yf. A big GEMM (Vp x N x D) that nothing downstream reads.
    CK(cudaStreamWaitEvent(st.weight, st.on_main, 0));
    CK(bwd_w::gemm_bwd_weight_launcher(ac.logits, ac.Yf, mdl.dwte, c.Vp, N, D, st.weight));

    CK(fwd_gemm::gemm_launcher(ac.logits, mdl.wte, ac.dYf, N, c.Vp, D, st.main));               // dYf = dLogits wte
    CK(cudaEventRecord(st.on_main, st.main));

    // ---- final LayerNorm: the first write into the residual-gradient buffer.  dres = dX_L ----
    CK(cudaStreamWaitEvent(st.ln, st.on_main, 0));
    bwd_ln::layernorm_2d_bwd_phi_beta_launcher(ac.XL, ac.dYf, ac.muf, ac.rsf, mdl.dphif, mdl.dbetaf, N, D, st.ln);

    bwd_ln::layernorm2d_bwd_inp_launcher(ac.XL, ac.dYf, mdl.phif, ac.muf, ac.rsf, ac.s.dres, N, D, st.main);

    // ---- blocks, last to first.  dres = dX_l after block l ----
    for (int l = L - 1; l >= 0; --l) {
        block_backward(mdl.bp[l], (l == 0) ? ac.X0 : ac.a[l - 1].X2, ac.a[l], mdl.bg[l], ac.s, st, ac.B, ac.T, c.H, D, c.F);
    }

    // ---- embedding. Every stream is joined, so the head's half of dwte is in place ----
    CK(bwd_emb::embedding_bwd_pos_launcher(ac.s.dres, mdl.dwpe, ac.B, ac.T, D, st.main));
    CK(bwd_emb::embedding_bwd_tok_launcher(ac.tokens, ac.s.dres, mdl.dwte, N, D, st.main));

    CK(cudaGetLastError());
}

// One AdamW step from the gradients in mdl.grad (which carry loss_scale). No host sync.
void model_step(Model& mdl, const AdamW& hp, const float loss_scale, cudaStream_t stream) {
    mdl.step += 1;

    const float inv_bc1 = 1.0f / (1.0f - powf(hp.beta1, (float)mdl.step));
    const float inv_bc2 = 1.0f / (1.0f - powf(hp.beta2, (float)mdl.step));
    const float inv_scale = 1.0f / loss_scale;

    CK(cudaMemsetAsync(mdl.sumsq, 0, sizeof(double), stream));
    CK(opt_adamw::grad_sumsq_launcher(mdl.grad, mdl.sumsq, mdl.n_params, stream));

    const size_t nd = mdl.n_decay;

    CK(opt_adamw::adamw_step_launcher(mdl.w32, mdl.w16, mdl.grad, mdl.m, mdl.v, mdl.sumsq, nd,
        hp.lr, hp.beta1, hp.beta2, hp.eps, hp.wd, inv_bc1, inv_bc2, inv_scale, hp.max_norm, stream));
    CK(opt_adamw::adamw_step_launcher(mdl.w32 + nd, mdl.w16 + nd, mdl.grad + nd, mdl.m + nd, mdl.v + nd, mdl.sumsq, mdl.n_params - nd,
        hp.lr, hp.beta1, hp.beta2, hp.eps, 0.0f, inv_bc1, inv_bc2, inv_scale, hp.max_norm, stream));
}

// Mean loss of the last model_loss. Waits for the device.
double model_mean_loss(const ModelActs& ac) {
    std::vector<float> h(ac.N);
    CK(cudaDeviceSynchronize());        // the streams are non-blocking: a plain memcpy would not wait for them
    CK(cudaMemcpy(h.data(), ac.row_loss, sizeof(float) * ac.N, cudaMemcpyDeviceToHost));

    double sum = 0.0;
    for (int i = 0; i < ac.N; ++i) { sum += (double)h[i]; }
    return sum / ac.N;
}


// ---------------------------------------------------------------------------------------
// The training run. Left out when another file includes this one for the model (inference.cu
// and the tests define GPT2_NO_MAIN).
//
//     training.exe [steps]
//
// GPT-2 medium from a GPT-2 initialisation, trained on one fixed batch of random token ids
// (there is no data loader yet). The first loss must be near ln(V) = 10.82 and the loss must
// fall: that the model can memorise the batch is the end-to-end test of forward, loss,
// backward and optimiser together.
// ---------------------------------------------------------------------------------------
#ifndef GPT2_NO_MAIN

int main(int argc, char** argv) {
    CK(cudaFree(nullptr));
    CK(cudaProfilerStop());

    const int STEPS = (argc > 1) ? atoi(argv[1]) : 40;
    const float LOSS_SCALE = 65536.0f;
    const AdamW opt = { 1e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1.0f };

    ModelConfig cfg;
    cfg.L = 24; cfg.H = 16; cfg.D = 1024; cfg.F = 4096; cfg.V = 50257; cfg.Vp = 50304; cfg.Tmax = 1024;

    const int B = 2, T = 512;
    const int N = B * T;

    printf("GPT-2 medium: L=%d, D=%d, H=%d, V=%d padded to %d;  batch B=%d T=%d (N=%d rows)\n", cfg.L, cfg.D, cfg.H, cfg.V, cfg.Vp, B, T, N);

    const BlockStreams multi  = make_streams(true);
    const BlockStreams serial = make_streams(false);

    size_t free_before = 0, free_after = 0, total = 0;
    CK(cudaMemGetInfo(&free_before, &total));

    Model mdl = model_create(cfg);
    ModelActs ac = acts_create(cfg, B, T);
    model_init_gpt2(mdl, 1u);

    CK(cudaMemGetInfo(&free_after, &total));
    printf("  %.1f M parameters, %.2f GB of device memory (weights, moments, gradients, activations)\n",
           mdl.n_params / 1e6, (free_before - free_after) / (1024.0 * 1024.0 * 1024.0));

    // ---- one fixed batch: random token ids, each position's target is the next token ----
    uint32_t seed = 12345u;
    std::vector<int> tok(N), tgt(N);
    for (int i = 0; i < N; ++i) {
        seed = seed * 1664525u + 1013904223u;
        tok[i] = (int)((seed >> 8) % (uint32_t)cfg.V);
    }
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) { tgt[b * T + t] = (t + 1 < T) ? tok[b * T + t + 1] : tok[b * T]; }
    }
    CK(cudaMemcpy(ac.tokens, tok.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ac.targets, tgt.data(), sizeof(int) * N, cudaMemcpyHostToDevice));

    // ---- first loss ----
    model_forward(mdl, ac, multi);
    model_loss(mdl, ac, multi, LOSS_SCALE);
    const double first_loss = model_mean_loss(ac);
    printf("  first loss %.4f   (ln V = %.4f)\n", first_loss, log((double)cfg.V));

    // ---- timings. The backward only reads dLogits, so it can be repeated; the loss cannot ----
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventCreate(&e2));
    const int RUNS = 5;
    float ms = 0.0f;

    model_backward(mdl, ac, multi);
    model_backward(mdl, ac, serial);
    CK(cudaDeviceSynchronize());

    for (int round = 0; round < 2; ++round) {
        float bwd[2] = {0.0f, 0.0f};
        for (int which = 0; which < 2; ++which) {
            const BlockStreams& st = (which == 0) ? serial : multi;
            CK(cudaEventRecord(e0, st.main));
            for (int i = 0; i < RUNS; ++i) { model_backward(mdl, ac, st); }
            CK(cudaEventRecord(e1, st.main));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&bwd[which], e0, e1));
        }
        printf("  backward, one stream: %.2f ms    four streams: %.2f ms    (%.2fx)\n", bwd[0] / RUNS, bwd[1] / RUNS, bwd[0] / bwd[1]);
    }

    CK(cudaEventRecord(e0, multi.main));
    for (int i = 0; i < RUNS; ++i) { model_forward(mdl, ac, multi); model_loss(mdl, ac, multi, LOSS_SCALE); }
    CK(cudaEventRecord(e1, multi.main));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("  forward + loss:       %.2f ms\n", ms / RUNS);

    // ---- the training loop ----
    printf("  training on the one batch: AdamW lr %.0e, betas %.2f / %.2f, weight decay %.2f, clip %.1f, loss scale %.0f\n",
           opt.lr, opt.beta1, opt.beta2, opt.wd, opt.max_norm, LOSS_SCALE);

    double loss = first_loss, step_ms = 0.0, opt_ms = 0.0;

    for (int step = 0; step < STEPS; ++step) {
        CK(cudaEventRecord(e0, multi.main));
        model_forward(mdl, ac, multi);
        model_loss(mdl, ac, multi, LOSS_SCALE);
        model_backward(mdl, ac, multi);
        CK(cudaEventRecord(e1, multi.main));
        model_step(mdl, opt, LOSS_SCALE, multi.main);
        CK(cudaEventRecord(e2, multi.main));

        loss = model_mean_loss(ac);         // waits for the device

        double sumsq = 0.0;
        CK(cudaMemcpy(&sumsq, mdl.sumsq, sizeof(double), cudaMemcpyDeviceToHost));

        if (step > 0) {
            CK(cudaEventElapsedTime(&ms, e0, e1)); step_ms += ms;
            CK(cudaEventElapsedTime(&ms, e1, e2)); opt_ms += ms;
        }
        if ((step < 5) || (step % 5 == 0) || (step == STEPS - 1)) {
            printf("    step %3d   loss %8.4f   gradient norm %.4f\n", step, loss, sqrt(sumsq) / LOSS_SCALE);
        }
    }
    if (STEPS > 1) { printf("  per step: forward + loss + backward %.2f ms, optimiser %.2f ms\n", step_ms / (STEPS - 1), opt_ms / (STEPS - 1)); }

    int bad = 0;
    if (!(fabs(first_loss - log((double)cfg.V)) < 0.5)) { printf("  FAIL: first loss is not near ln V\n"); ++bad; }
    if (!(loss < first_loss - 1.0))                    { printf("  FAIL: the loss did not fall\n"); ++bad; }
    if (bad == 0) { printf("  OK: first loss near ln V, and the loss falls on a fixed batch\n"); }

    acts_free(ac);
    model_free(mdl);
    return bad == 0 ? 0 : 1;
}

#endif

#endif   // GPT2_TRAINING_CU
