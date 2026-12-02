// One transformer block (training.cu, section 1), forward and backward, checked end to end against a
// double-precision CPU reference of the whole block (ref.h).
//
// Build (from a shell with cl.exe on PATH):
//     nvcc -O3 -arch=sm_86 -Xcompiler "/openmp" -o block_test.exe block_test.cu
// (/openmp only speeds up the CPU reference.)
//
// The block leaves the LayerNorm in front of the block's forward and the one behind its backward
// to the caller. Here they are LN1 on the way in and "LN3" (a stand-in for the next block's
// LayerNorm) on the way back, so the test covers X0 -> Y and dY -> dX0.

#define GPT2_NO_MAIN
#include "training.cu"
#include "ref.h"

int main() {
    CK(cudaFree(nullptr));
    CK(cudaProfilerStop());

    // GPT-2 medium. Two sequences of 512, so the batch dimension goes through every kernel.
    const int B = 2, T = 512, H = 16;
    const int d = 64;
    const int D = H * d;      // 1024
    const int F = 4 * D;      // 4096
    const int N = B * T;      // 1024 rows

    printf("one block, GPT-2 medium: B=%d T=%d (N=%d rows), D=%d, H=%d, F=%d\n", B, T, N, D, H, F);

    // ---- parameters and inputs ----
    // Weights are about the size GPT-2 initialises them to (std 0.02); Wqkv is larger so the
    // attention rows are not close to uniform.
    RefBlockParams hp;
    hp.phi1 = random_halves(D, 0.5, 1.5);   hp.beta1 = random_halves(D, -0.5, 0.5);
    hp.phi2 = random_halves(D, 0.5, 1.5);   hp.beta2 = random_halves(D, -0.5, 0.5);
    const dvec h_phi3 = random_halves(D, 0.5, 1.5),  h_beta3 = random_halves(D, -0.5, 0.5);
    hp.Wqkv = random_halves((size_t)D * 3 * D, -0.07, 0.07);    hp.bqkv = random_halves(3 * D, -0.1, 0.1);
    hp.Wo   = random_halves((size_t)D * D, -0.035, 0.035);      hp.bo   = random_halves(D, -0.1, 0.1);
    hp.W1   = random_halves((size_t)D * F, -0.035, 0.035);      hp.b1   = random_halves(F, -0.1, 0.1);
    hp.W2   = random_halves((size_t)F * D, -0.035, 0.035);      hp.b2   = random_halves(D, -0.1, 0.1);
    const dvec h_X0   = random_halves((size_t)N * D, -1.0, 1.0);
    const dvec h_dY   = random_halves((size_t)N * D, -1.0, 1.0);

    BlockParams p;
    p.phi1 = upload(hp.phi1); p.beta1 = upload(hp.beta1);
    p.Wqkv = upload(hp.Wqkv); p.bqkv  = upload(hp.bqkv);
    p.Wo   = upload(hp.Wo);   p.bo    = upload(hp.bo);
    p.phi2 = upload(hp.phi2); p.beta2 = upload(hp.beta2);
    p.W1   = upload(hp.W1);   p.b1    = upload(hp.b1);
    p.W2   = upload(hp.W2);   p.b2    = upload(hp.b2);
    p.phi3 = upload(h_phi3);  p.beta3 = upload(h_beta3);

    half* d_X0 = upload(h_X0);
    half* d_dY = upload(h_dY);

    BlockActs a;
    a.A = dev_half((size_t)N * D);       a.mu1 = dev_float(N);  a.rs1 = dev_float(N);
    a.QKV = dev_half((size_t)N * 3 * D);
    a.O = dev_half((size_t)N * D);       a.lse = dev_float((size_t)B * H * T);
    a.U = dev_half((size_t)N * D);
    a.X1 = dev_half((size_t)N * D);      a.Mn = dev_half((size_t)N * D);  a.mu2 = dev_float(N);  a.rs2 = dev_float(N);
    a.G = dev_half((size_t)N * F);       a.dgelu = dev_half((size_t)N * F);
    a.R = dev_half((size_t)N * D);
    a.X2 = dev_half((size_t)N * D);      a.Y = dev_half((size_t)N * D);   a.mu3 = dev_float(N);  a.rs3 = dev_float(N);

    BlockGrads g;
    g.dphi1 = dev_float(D); g.dbeta1 = dev_float(D);
    g.dWqkv = dev_float((size_t)D * 3 * D); g.dbqkv = dev_float(3 * D);
    g.dWo = dev_float((size_t)D * D); g.dbo = dev_float(D);
    g.dphi2 = dev_float(D); g.dbeta2 = dev_float(D);
    g.dW1 = dev_float((size_t)D * F); g.db1 = dev_float(F);
    g.dW2 = dev_float((size_t)F * D); g.db2 = dev_float(D);
    float* d_dphi3 = dev_float(D);
    float* d_dbeta3 = dev_float(D);

    BlockScratch s;
    s.dres = dev_half((size_t)N * D);
    s.dZ   = dev_half((size_t)N * F);
    s.dMn  = dev_half((size_t)N * D);
    s.dO   = dev_half((size_t)N * D);
    s.dQKV = dev_half((size_t)N * 3 * D);
    s.dA   = dev_half((size_t)N * D);
    s.row_dot = dev_float((size_t)B * H * T);

    // ---- streams: `multi` is the real thing, `serial` the plain order ----
    const BlockStreams multi  = make_streams(true);
    const BlockStreams serial = make_streams(false);

    // ---- GPU: the multi-stream version is the one that gets checked ----
    fwd_ln::layerNorm2d_fwd_launcher(d_X0, p.phi1, p.beta1, a.A, a.mu1, a.rs1, N, D, multi.main);
    block_forward(p, d_X0, a, multi, B, T, H, D, F);

    bwd_ln::layernorm_2d_bwd_phi_beta_launcher(a.X2, d_dY, a.mu3, a.rs3, d_dphi3, d_dbeta3, N, D, multi.ln);
    bwd_ln::layernorm2d_bwd_inp_launcher(a.X2, d_dY, p.phi3, a.mu3, a.rs3, s.dres, N, D, multi.main);
    block_backward(p, d_X0, a, g, s, multi, B, T, H, D, F);
    CK(cudaDeviceSynchronize());

    // ---- CPU reference ----
    printf("computing the CPU reference ...\n");
    RefBlockActs ra;
    RefBlockGrads rg;
    dvec r_Y, r_mu3, r_rs3, r_dphi3, r_dbeta3;

    ref_block_forward(hp, h_X0, ra, B, T, H, D, F);
    ref_ln(ra.X2, h_phi3, h_beta3, r_Y, r_mu3, r_rs3, N, D);

    dvec r_dres((size_t)N * D, 0.0);
    ref_ln_bwd(ra.X2, r_mu3, r_rs3, h_phi3, h_dY, r_dres, r_dphi3, r_dbeta3, N, D);             // dres = dX2
    ref_block_backward(hp, h_X0, ra, r_dres, rg, B, T, H, D, F);                                // dres = dX0

    // ---- compare ----
    int bad = 0;

    printf("forward (activations, half):\n");
    bad += compare("A",    ra.A,   fetch(a.A,   (size_t)N * D));
    bad += compare("QKV",  ra.QKV, fetch(a.QKV, (size_t)N * 3 * D));
    bad += compare("O",    ra.O,   fetch(a.O,   (size_t)N * D));
    bad += compare("U",    ra.U,   fetch(a.U,   (size_t)N * D));
    bad += compare("X1",   ra.X1,  fetch(a.X1,  (size_t)N * D));
    bad += compare("Mn",   ra.Mn,  fetch(a.Mn,  (size_t)N * D));
    bad += compare("G",    ra.G,   fetch(a.G,   (size_t)N * F));
    bad += compare("R",    ra.R,   fetch(a.R,   (size_t)N * D));
    bad += compare("X2",   ra.X2,  fetch(a.X2,  (size_t)N * D));
    bad += compare("Y",    r_Y,    fetch(a.Y,   (size_t)N * D));

    printf("backward (activation gradients, half):\n");
    bad += compare("dZ",   rg.dZ,   fetch(s.dZ,   (size_t)N * F));
    bad += compare("dMn",  rg.dMn,  fetch(s.dMn,  (size_t)N * D));
    bad += compare("dO",   rg.dO,   fetch(s.dO,   (size_t)N * D));
    bad += compare("dQKV", rg.dQKV, fetch(s.dQKV, (size_t)N * 3 * D));
    bad += compare("dA",   rg.dA,   fetch(s.dA,   (size_t)N * D));
    bad += compare("dX0",  r_dres,  fetch(s.dres, (size_t)N * D));

    printf("backward (parameter gradients, float):\n");
    bad += compare("dphi3",  r_dphi3,   fetch(d_dphi3,  D));
    bad += compare("dbeta3", r_dbeta3,  fetch(d_dbeta3, D));
    bad += compare("dW2",    rg.dW2,    fetch(g.dW2,    (size_t)F * D));
    bad += compare("db2",    rg.db2,    fetch(g.db2,    D));
    bad += compare("dW1",    rg.dW1,    fetch(g.dW1,    (size_t)D * F));
    bad += compare("db1",    rg.db1,    fetch(g.db1,    F));
    bad += compare("dphi2",  rg.dphi2,  fetch(g.dphi2,  D));
    bad += compare("dbeta2", rg.dbeta2, fetch(g.dbeta2, D));
    bad += compare("dWo",    rg.dWo,    fetch(g.dWo,    (size_t)D * D));
    bad += compare("dbo",    rg.dbo,    fetch(g.dbo,    D));
    bad += compare("dWqkv",  rg.dWqkv,  fetch(g.dWqkv,  (size_t)D * 3 * D));
    bad += compare("dbqkv",  rg.dbqkv,  fetch(g.dbqkv,  3 * D));
    bad += compare("dphi1",  rg.dphi1,  fetch(g.dphi1,  D));
    bad += compare("dbeta1", rg.dbeta1, fetch(g.dbeta1, D));

    printf(bad == 0 ? "ALL OK\n" : "%d tensors out of tolerance\n", bad);

    // ---- timing ----
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&stop));
    const int WARMUP = 20, RUNS = 50;
    float fwd_ms = 0.0f;

    // The start and stop markers go on the main stream. block_backward ends with main waiting on
    // the side streams, so the stop marker is only reached when all of them have drained.
    for (int i = 0; i < WARMUP + RUNS; ++i) {
        if (i == WARMUP) { CK(cudaEventRecord(start, multi.main)); }
        fwd_ln::layerNorm2d_fwd_launcher(d_X0, p.phi1, p.beta1, a.A, a.mu1, a.rs1, N, D, multi.main);
        block_forward(p, d_X0, a, multi, B, T, H, D, F);
    }
    CK(cudaEventRecord(stop, multi.main));
    CK(cudaEventSynchronize(stop));
    CK(cudaEventElapsedTime(&fwd_ms, start, stop));
    printf("block forward:                 %.4f ms  (%d rows)\n", fwd_ms / RUNS, N);

    // Serial and multi-stream backward, alternated a few times so drift does not favour either.
    for (int round = 0; round < 3; ++round) {
        float ms[2] = {0.0f, 0.0f};

        for (int which = 0; which < 2; ++which) {
            const BlockStreams& st = (which == 0) ? serial : multi;

            for (int i = 0; i < WARMUP + RUNS; ++i) {
                if (i == WARMUP) { CK(cudaEventRecord(start, st.main)); }
                bwd_ln::layernorm_2d_bwd_phi_beta_launcher(a.X2, d_dY, a.mu3, a.rs3, d_dphi3, d_dbeta3, N, D, st.ln);
                bwd_ln::layernorm2d_bwd_inp_launcher(a.X2, d_dY, p.phi3, a.mu3, a.rs3, s.dres, N, D, st.main);
                block_backward(p, d_X0, a, g, s, st, B, T, H, D, F);
            }
            CK(cudaEventRecord(stop, st.main));
            CK(cudaEventSynchronize(stop));
            CK(cudaEventElapsedTime(&ms[which], start, stop));
        }

        printf("block backward, one stream:    %.4f ms    four streams: %.4f ms    (%.2fx)\n", ms[0] / RUNS, ms[1] / RUNS, ms[0] / ms[1]);
    }

    return bad == 0 ? 0 : 1;
}
