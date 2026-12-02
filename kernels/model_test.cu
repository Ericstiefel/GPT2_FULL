// The model in training.cu against a double-precision CPU reference.
//
// Build (from a shell with cl.exe on PATH):
//     nvcc -O3 -arch=sm_86 -Xcompiler "/openmp" -o model_test.exe model_test.cu
//
//   1. A small model (2 blocks, vocabulary 1000 padded to 1024) against the reference of
//      everything: embedding, blocks, final LayerNorm, tied head, loss, and the gradient of
//      every parameter.
//   2. One AdamW step on that model against the formula.
//
// The full-size run (GPT-2 medium, first loss, timings, training on a batch) is training.cu itself.

#define GPT2_NO_MAIN
#include "training.cu"
#include "ref.h"


static const float LOSS_SCALE = 65536.0f;

// One LCG for token ids, separate from the one in ref.h so the weights do not depend on it.
static uint32_t g_tok_seed = 12345u;
static int random_token(const int V) {
    g_tok_seed = g_tok_seed * 1664525u + 1013904223u;
    return (int)((g_tok_seed >> 8) % (uint32_t)V);
}

// ---------------------------------------------------------------------------------------
// Parts 1 and 2: small model against the CPU reference
// ---------------------------------------------------------------------------------------

static int check_small(const BlockStreams& st) {
    ModelConfig cfg;
    cfg.L = 2; cfg.H = 16; cfg.D = 1024; cfg.F = 4096; cfg.V = 1000; cfg.Vp = 1024; cfg.Tmax = 128;

    const int B = 2, T = 128;
    const int L = cfg.L, H = cfg.H, D = cfg.D, F = cfg.F, V = cfg.V, Vp = cfg.Vp;
    const int N = B * T;

    printf("== 1. small model against the CPU reference: L=%d, B=%d T=%d (N=%d rows), D=%d, V=%d padded to %d ==\n", L, B, T, N, D, V, Vp);

    Model mdl = model_create(cfg);
    ModelActs ac = acts_create(cfg, B, T);

    // ---- parameters: larger than GPT-2's init, so attention and softmax are far from uniform ----
    std::vector<RefBlockParams> hp(L);
    for (int l = 0; l < L; ++l) {
        hp[l].phi1 = random_halves(D, 0.5, 1.5);   hp[l].beta1 = random_halves(D, -0.5, 0.5);
        hp[l].phi2 = random_halves(D, 0.5, 1.5);   hp[l].beta2 = random_halves(D, -0.5, 0.5);
        hp[l].Wqkv = random_halves((size_t)D * 3 * D, -0.07, 0.07);    hp[l].bqkv = random_halves(3 * D, -0.1, 0.1);
        hp[l].Wo   = random_halves((size_t)D * D, -0.035, 0.035);      hp[l].bo   = random_halves(D, -0.1, 0.1);
        hp[l].W1   = random_halves((size_t)D * F, -0.035, 0.035);      hp[l].b1   = random_halves(F, -0.1, 0.1);
        hp[l].W2   = random_halves((size_t)F * D, -0.035, 0.035);      hp[l].b2   = random_halves(D, -0.1, 0.1);

        upload_to(mdl.bp[l].phi1, hp[l].phi1);  upload_to(mdl.bp[l].beta1, hp[l].beta1);
        upload_to(mdl.bp[l].phi2, hp[l].phi2);  upload_to(mdl.bp[l].beta2, hp[l].beta2);
        upload_to(mdl.bp[l].Wqkv, hp[l].Wqkv);  upload_to(mdl.bp[l].bqkv, hp[l].bqkv);
        upload_to(mdl.bp[l].Wo, hp[l].Wo);      upload_to(mdl.bp[l].bo, hp[l].bo);
        upload_to(mdl.bp[l].W1, hp[l].W1);      upload_to(mdl.bp[l].b1, hp[l].b1);
        upload_to(mdl.bp[l].W2, hp[l].W2);      upload_to(mdl.bp[l].b2, hp[l].b2);
    }
    const dvec h_phif = random_halves(D, 0.5, 1.5), h_betaf = random_halves(D, -0.5, 0.5);
    const dvec h_wpe = random_halves((size_t)cfg.Tmax * D, -0.5, 0.5);
    dvec h_wte = random_halves((size_t)V * D, -0.1, 0.1);
    h_wte.resize((size_t)Vp * D, 0.0);                          // padded rows: zero

    upload_to(mdl.phif, h_phif);  upload_to(mdl.betaf, h_betaf);
    upload_to(mdl.wpe, h_wpe);    upload_to(mdl.wte, h_wte);

    // ---- batch: repeated tokens (the scatter-add must sum them) and the last real token / target ----
    std::vector<int> tok(N), tgt(N);
    for (int i = 0; i < N; ++i) { tok[i] = random_token(V); tgt[i] = random_token(V); }
    tok[5] = tok[3]; tok[200] = tok[3]; tok[7] = V - 1;
    tgt[0] = V - 1;  tgt[1] = 0;
    CK(cudaMemcpy(ac.tokens, tok.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ac.targets, tgt.data(), sizeof(int) * N, cudaMemcpyHostToDevice));

    // ---- GPU ----
    model_forward(mdl, ac, st);
    CK(cudaDeviceSynchronize());
    const dvec g_logits = fetch(ac.logits, (size_t)N * Vp);     // before the loss overwrites them

    model_loss(mdl, ac, st, LOSS_SCALE);
    model_backward(mdl, ac, st);
    CK(cudaDeviceSynchronize());

    // ---- CPU reference: forward ----
    printf("computing the CPU reference ...\n");
    dvec r_X0((size_t)N * D);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < D; ++c) { r_X0[(size_t)r * D + c] = h_wte[(size_t)tok[r] * D + c] + h_wpe[(size_t)(r % T) * D + c]; }
    }

    std::vector<RefBlockActs> ra(L);
    std::vector<RefBlockGrads> rg(L);
    for (int l = 0; l < L; ++l) { ref_block_forward(hp[l], (l == 0) ? r_X0 : ra[l - 1].X2, ra[l], B, T, H, D, F); }

    dvec r_Yf, r_muf, r_rsf, r_logits;
    ref_ln(ra[L - 1].X2, h_phif, h_betaf, r_Yf, r_muf, r_rsf, N, D);
    ref_linear_bwd_inp(r_Yf, h_wte, r_logits, N, D, Vp);

    // ---- CPU reference: loss ----
    const double gs = (double)LOSS_SCALE / N;
    double r_loss = 0.0;
    dvec r_dlogits((size_t)N * Vp, 0.0);
    for (int r = 0; r < N; ++r) {
        const double* x = &r_logits[(size_t)r * Vp];
        double mx = -1e300, sum = 0.0;
        for (int c = 0; c < V; ++c) { if (x[c] > mx) { mx = x[c]; } }
        for (int c = 0; c < V; ++c) { sum += exp(x[c] - mx); }
        const double lse = mx + log(sum);
        r_loss += lse - x[tgt[r]];
        for (int c = 0; c < V; ++c) { r_dlogits[(size_t)r * Vp + c] = (exp(x[c] - lse) - (c == tgt[r] ? 1.0 : 0.0)) * gs; }
    }
    r_loss /= N;

    // ---- CPU reference: backward ----
    dvec r_dYf, r_dwte, r_unused, r_dphif, r_dbetaf;
    ref_linear(r_dlogits, h_wte, dvec(D, 0.0), r_dYf, N, Vp, D);
    ref_linear_bwd_weight(r_dlogits, r_Yf, r_dwte, r_unused, Vp, N, D);

    dvec r_dres((size_t)N * D, 0.0);
    ref_ln_bwd(ra[L - 1].X2, r_muf, r_rsf, h_phif, r_dYf, r_dres, r_dphif, r_dbetaf, N, D);
    for (int l = L - 1; l >= 0; --l) { ref_block_backward(hp[l], (l == 0) ? r_X0 : ra[l - 1].X2, ra[l], r_dres, rg[l], B, T, H, D, F); }

    dvec r_dwpe((size_t)cfg.Tmax * D, 0.0);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < D; ++c) {
            r_dwpe[(size_t)(r % T) * D + c] += r_dres[(size_t)r * D + c];
            r_dwte[(size_t)tok[r] * D + c]  += r_dres[(size_t)r * D + c];
        }
    }

    // ---- compare ----
    int bad = 0;
    char name[32];

    printf("forward:\n");
    bad += compare("X0", r_X0, fetch(ac.X0, (size_t)N * D));
    for (int l = 0; l < L; ++l) {
        snprintf(name, sizeof(name), "X%d", l + 1);
        bad += compare(name, ra[l].X2, fetch(ac.a[l].X2, (size_t)N * D));
    }
    bad += compare("Yf", r_Yf, fetch(ac.Yf, (size_t)N * D));
    bad += compare("logits", r_logits, g_logits);

    const double g_loss = model_mean_loss(ac);
    const int loss_ok = fabs(g_loss - r_loss) <= 2e-3 * fabs(r_loss);
    printf("  loss      %s  GPU %.6f, reference %.6f\n", loss_ok ? "OK  " : "FAIL", g_loss, r_loss);
    bad += loss_ok ? 0 : 1;

    printf("backward (activation gradients, half; all carry the loss scale %.0f):\n", LOSS_SCALE);
    bad += compare("dLogits", r_dlogits, fetch(ac.logits, (size_t)N * Vp));
    bad += compare("dYf", r_dYf, fetch(ac.dYf, (size_t)N * D));
    bad += compare("dX0", r_dres, fetch(ac.s.dres, (size_t)N * D));

    printf("backward (parameter gradients, float):\n");
    bad += compare("dphif",  r_dphif,  fetch(mdl.dphif,  D));
    bad += compare("dbetaf", r_dbetaf, fetch(mdl.dbetaf, D));
    for (int l = L - 1; l >= 0; --l) {
        const BlockGrads& g = mdl.bg[l];
        printf(" block %d\n", l);
        bad += compare("dW2",    rg[l].dW2,    fetch(g.dW2,    (size_t)F * D));
        bad += compare("db2",    rg[l].db2,    fetch(g.db2,    D));
        bad += compare("dW1",    rg[l].dW1,    fetch(g.dW1,    (size_t)D * F));
        bad += compare("db1",    rg[l].db1,    fetch(g.db1,    F));
        bad += compare("dphi2",  rg[l].dphi2,  fetch(g.dphi2,  D));
        bad += compare("dbeta2", rg[l].dbeta2, fetch(g.dbeta2, D));
        bad += compare("dWo",    rg[l].dWo,    fetch(g.dWo,    (size_t)D * D));
        bad += compare("dbo",    rg[l].dbo,    fetch(g.dbo,    D));
        bad += compare("dWqkv",  rg[l].dWqkv,  fetch(g.dWqkv,  (size_t)D * 3 * D));
        bad += compare("dbqkv",  rg[l].dbqkv,  fetch(g.dbqkv,  3 * D));
        bad += compare("dphi1",  rg[l].dphi1,  fetch(g.dphi1,  D));
        bad += compare("dbeta1", rg[l].dbeta1, fetch(g.dbeta1, D));
    }
    printf(" embedding\n");
    bad += compare("dwpe", r_dwpe, fetch(mdl.dwpe, (size_t)cfg.Tmax * D));
    bad += compare("dwte", r_dwte, fetch(mdl.dwte, (size_t)Vp * D));

    // ---- 2. one AdamW step against the formula, from the GPU's own gradients ----
    printf("== 2. one AdamW step ==\n");
    const size_t n = mdl.n_params;
    const AdamW opt = { 1e-3f, 0.9f, 0.999f, 1e-8f, 0.1f, 1.0f };

    // The master weights start as the halves that were uploaded.
    const dvec w0 = fetch(mdl.w16, n);
    {
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) { f[i] = (float)w0[i]; }
        CK(cudaMemcpy(mdl.w32, f.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
    }
    const dvec grad = fetch(mdl.grad, n);

    model_step(mdl, opt, LOSS_SCALE, st.main);
    CK(cudaDeviceSynchronize());

    const dvec w1 = fetch(mdl.w32, n);
    const dvec h1 = fetch(mdl.w16, n);

    double sumsq = 0.0;
    for (size_t i = 0; i < n; ++i) { sumsq += grad[i] * grad[i]; }
    const double norm = sqrt(sumsq) / LOSS_SCALE;
    const double clip = (norm > opt.max_norm) ? opt.max_norm / norm : 1.0;

    size_t bad_w = 0, bad_h = 0, moved = 0;
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double gc = grad[i] * clip / LOSS_SCALE;
        const double wd = (i < mdl.n_decay) ? opt.wd : 0.0;
        // First step: m_hat = gc, v_hat = gc^2.
        const double expect = w0[i] - opt.lr * (gc / (fabs(gc) + opt.eps) + wd * w0[i]);
        const double err = fabs(w1[i] - expect);

        if (err > max_err) { max_err = err; }
        if (!(err <= 1e-3 * opt.lr)) { ++bad_w; }
        if (h1[i] != (double)__half2float(__float2half((float)w1[i]))) { ++bad_h; }
        if (w1[i] != w0[i]) { ++moved; }
    }
    printf("  gradient norm %.4f (clip factor %.4f), %zu parameters, %zu moved\n", norm, clip, n, moved);
    printf("  master weights %s  max error %.2e (lr = %.0e), %zu out of tolerance\n", bad_w == 0 ? "OK  " : "FAIL", max_err, opt.lr, bad_w);
    printf("  half copy      %s  %zu differ from half(master)\n", bad_h == 0 ? "OK  " : "FAIL", bad_h);
    bad += (bad_w == 0 ? 0 : 1) + (bad_h == 0 ? 0 : 1);

    acts_free(ac);
    model_free(mdl);

    printf(bad == 0 ? "ALL OK\n" : "%d checks failed\n", bad);
    return bad;
}


int main() {
    CK(cudaFree(nullptr));
    CK(cudaProfilerStop());

    const BlockStreams multi = make_streams(true);

    return check_small(multi) == 0 ? 0 : 1;
}
