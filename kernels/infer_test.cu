// The engine in inference.cu, checked.
//
// Build (from a shell with cl.exe on PATH):
//     nvcc -O3 -arch=sm_86 -Xcompiler "/openmp" -o infer_test.exe infer_test.cu
//
//   1. Cached decode against the full forward. Four slots at different positions (others idle)
//      are stepped token by token; every step's logits must match the row the plain forward
//      (model_forward, no cache) gives for that sequence and position.
//   2. The sampler against the softmax it is supposed to draw from.
//
// The full-size run (GPT-2 medium, timings, the simulated request queue) is inference.cu itself.

#define GPT2_NO_MAIN
#include "inference.cu"
#include "ref.h"


static uint32_t g_tok_seed = 4242u;
static uint32_t random_u32() {
    g_tok_seed = g_tok_seed * 1664525u + 1013904223u;
    return g_tok_seed >> 8;
}



// ---------------------------------------------------------------------------------------
// Parts 1 and 2
// ---------------------------------------------------------------------------------------

static int check_decode(const BlockStreams& st) {
    ModelConfig cfg;
    cfg.L = 2; cfg.H = 16; cfg.D = 1024; cfg.F = 4096; cfg.V = 1000; cfg.Vp = 1024; cfg.Tmax = 256;

    const int V = cfg.V, Vp = cfg.Vp;
    const int NSEQ = 4, T = 256;
    const int S = 128, Tc = 256;

    printf("== 1. cached decode against the full forward: L=%d, D=%d, V=%d padded to %d, %d slots ==\n", cfg.L, cfg.D, V, Vp, S);

    Model mdl = model_create(cfg, false);
    model_init_random(mdl, 7u);

    // ---- reference: the four sequences through the plain forward, all positions at once ----
    ModelActs ac = acts_create(cfg, NSEQ, T);
    std::vector<int> seq(NSEQ * T);
    for (int i = 0; i < NSEQ * T; ++i) { seq[i] = (int)(random_u32() % (uint32_t)V); }
    CK(cudaMemcpy(ac.tokens, seq.data(), sizeof(int) * NSEQ * T, cudaMemcpyHostToDevice));

    model_forward(mdl, ac, st);
    CK(cudaDeviceSynchronize());
    const dvec r_logits = fetch(ac.logits, (size_t)NSEQ * T * Vp);

    // ---- decode: each sequence in its own slot, starting from a different prompt length ----
    // Prompt lengths: 1 (no prefill at all), 2 (one cached token), 100, 130 (prefill padded past 128).
    Engine e = engine_create(mdl, S, Tc, st.main);
    const int slot[NSEQ]   = { 0, 5, 77, 127 };
    const int prompt[NSEQ] = { 1, 2, 100, 130 };
    const int STEPS = 100;

    for (int i = 0; i < NSEQ; ++i) {
        if (prompt[i] > 1) { engine_prefill(e, slot[i], &seq[i * T], prompt[i] - 1); }
    }

    std::vector<dvec> ref(NSEQ), got(NSEQ);
    int wrong_token = 0;

    for (int k = 0; k < STEPS; ++k) {
        // Teacher forcing: feed the sequence's own next token, whatever was sampled.
        for (int i = 0; i < NSEQ; ++i) {
            const int pos = prompt[i] - 1 + k;
            e.h_tok[slot[i]] = seq[i * T + pos];
            e.h_pos[slot[i]] = pos;
        }

        engine_decode(e, 0.0f, (unsigned int)k);
        CK(cudaDeviceSynchronize());

        const dvec g = fetch(e.logits, (size_t)S * Vp);

        for (int i = 0; i < NSEQ; ++i) {
            const int pos = prompt[i] - 1 + k;
            const double* r = &r_logits[((size_t)i * T + pos) * Vp];
            const double* q = &g[(size_t)slot[i] * Vp];

            ref[i].insert(ref[i].end(), r, r + Vp);
            got[i].insert(got[i].end(), q, q + Vp);

            // Greedy token: must be the reference argmax, unless the two logits are a near tie.
            int best = 0;
            for (int c = 1; c < V; ++c) { if (r[c] > r[best]) { best = c; } }
            const int tok = e.h_next[slot[i]];
            if ((tok < 0) || (tok >= V) || (r[best] - r[tok] > 0.05)) { ++wrong_token; }
        }
    }

    int bad = 0;
    char name[32];
    for (int i = 0; i < NSEQ; ++i) {
        snprintf(name, sizeof(name), "slot %d", slot[i]);
        printf("  prompt %3d tokens, positions %3d .. %3d\n  ", prompt[i], prompt[i] - 1, prompt[i] - 2 + STEPS);
        bad += compare(name, ref[i], got[i]);
    }
    printf("  greedy tokens %s  %d of %d differ from the reference argmax\n", wrong_token == 0 ? "OK  " : "FAIL", wrong_token, NSEQ * STEPS);
    bad += (wrong_token == 0) ? 0 : 1;

    // ---- 2. the sampler ----
    // The same row of known logits in all S rows, many seeds: the token counts must follow
    // softmax(logits / temperature). The padded columns get a huge logit and must never win.
    printf("== 2. sampler against softmax ==\n");
    dvec row = random_halves(V, -3.0, 3.0);
    row.resize(Vp, 50.0);
    {
        dvec all((size_t)S * Vp);
        for (int s = 0; s < S; ++s) { for (int c = 0; c < Vp; ++c) { all[(size_t)s * Vp + c] = row[c]; } }
        upload_to(e.logits, all);
    }

    const int SEEDS = 400;
    const float temps[2] = { 1.0f, 0.5f };
    std::vector<int> tok(S);

    for (int ti = 0; ti < 2; ++ti) {
        const double temp = temps[ti];
        std::vector<int> count(V, 0);
        int out_of_range = 0;

        for (int seed = 0; seed < SEEDS; ++seed) {
            CK(fwd_sample::sample_tokens_launcher(e.logits, e.d_next, S, V, Vp, temps[ti], 1000u * ti + seed, st.main));
            CK(cudaStreamSynchronize(st.main));
            CK(cudaMemcpy(tok.data(), e.d_next, sizeof(int) * S, cudaMemcpyDeviceToHost));
            for (int s = 0; s < S; ++s) {
                if ((tok[s] < 0) || (tok[s] >= V)) { ++out_of_range; } else { ++count[tok[s]]; }
            }
        }

        const double n = (double)SEEDS * S;
        double z = 0.0;
        for (int c = 0; c < V; ++c) { z += exp(row[c] / temp); }

        // Chi-square over the tokens: for a correct sampler it is about (bins - 1), give or take
        // sqrt(2 bins). That only holds for bins that expect a handful of samples, so the rare
        // tokens (fewer than 5 expected) are pooled into one bin.
        double chi2 = 0.0, rare_expect = 0.0, rare_count = 0.0;
        int bins = 0;
        for (int c = 0; c < V; ++c) {
            const double expect = n * exp(row[c] / temp) / z;
            if (expect < 5.0) {
                rare_expect += expect;
                rare_count += count[c];
            } else {
                chi2 += (count[c] - expect) * (count[c] - expect) / expect;
                ++bins;
            }
        }
        if (rare_expect > 0.0) {
            chi2 += (rare_count - rare_expect) * (rare_count - rare_expect) / rare_expect;
            ++bins;
        }
        const double sigmas = (chi2 - (bins - 1)) / sqrt(2.0 * (bins - 1));
        const int ok = (out_of_range == 0) && (fabs(sigmas) < 5.0);
        printf("  temperature %.1f %s  %.0f samples, chi-square %.0f (expected %d, %+.1f sigma), %d tokens outside the vocabulary\n",
               temp, ok ? "OK  " : "FAIL", n, chi2, bins - 1, sigmas, out_of_range);
        bad += ok ? 0 : 1;
    }

    engine_free(e);
    acts_free(ac);
    model_free(mdl);

    printf(bad == 0 ? "ALL OK\n" : "%d checks failed\n", bad);
    return bad;
}


int main() {
    CK(cudaFree(nullptr));
    CK(cudaProfilerStop());

    const BlockStreams st = make_streams(false);

    return check_decode(st) == 0 ? 0 : 1;
}
