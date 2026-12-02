// INFERENCE: the whole inference process in one file.
//
//     1. the engine: decode slots, each with its own KV cache; prefill and the batched decode step
//     2. the scheduler: a queue of requests served with continuous (or static) batching
//     3. main(): GPT-2 medium, 128 slots, simulated requests
//
// The model itself (parameter layout, initialisation) comes from training.cu.
//
// Build (from a shell with cl.exe on PATH):
//     nvcc -O3 -arch=sm_86 -o inference.exe inference.cu
//
// =======================================================================================
// 1. THE ENGINE
// =======================================================================================
//// Inference: a fixed set of decode slots, each with its own KV cache, on top of the model in training.cu.
//
// A SLOT is one row of the decode batch plus that row's cache. The engine has S slots (a
// multiple of 128, because that is the row tile of the GEMMs). Two operations:
//
//   engine_prefill(slot, tokens, n)
//       Runs n tokens of ONE sequence through the model in parallel (the training forward's
//       kernels, B = 1) and stores every layer's keys and values in the slot's cache rows
//       0 .. n-1. It produces no logits.
//
//   engine_decode(temperature, seed)
//       One token for ALL slots at once. Slot s feeds token tok[s] at position pos[s], attends
//       to its cache rows 0 .. pos[s] (appending row pos[s] on the way), and gets one sampled
//       token back in next[s].
//
// A request with a prompt of P tokens is therefore: prefill the first P-1 tokens, then hand the
// LAST prompt token to decode at position P-1. That decode step produces the first generated
// token, so prefill never needs the head, and a slot that has just been prefilled joins the
// batch like any other.
//
// In a decode step every layer's linear maps are [S, D] matrices through the same GEMMs as
// training, LayerNorm and the residual adds are per-row kernels, and only attention is new
// (forward/attention_decode.cu). No kernel mixes rows, so slots are independent: an idle slot
// just computes a throwaway row (token 0 at position 0).
//
// The cache holds K and V only: per layer [S, Tc, 2D] halves. At D = 1024 that is 4 KB per
// cached token per layer, 98 KB per token over 24 layers.

#ifndef GPT2_INFERENCE_CU
#define GPT2_INFERENCE_CU

// This file's main() is used unless whoever includes it (a test) has already said GPT2_NO_MAIN.
// Either way training.cu's own main() must stay out.
#ifndef GPT2_NO_MAIN
#define GPT2_NO_MAIN
#define INFERENCE_OWNS_MAIN
#endif

#include "training.cu"

#include <algorithm>
#include <chrono>

namespace fwd_attn_dec {
#include "forward/attention_decode.cu"
}
namespace fwd_sample   {
#include "forward/sample.cu"
}

struct Engine {
    const Model* mdl;
    cudaStream_t stream;

    int S;      // slots = rows of the decode batch
    int Tc;     // cache rows per slot = longest sequence (prompt + generated), a multiple of 128

    std::vector<half*> cache;       // per layer: [S, Tc, 2D]   K | V

    // Host side of the slot state, in pinned memory so the copies can be queued on the stream.
    // The scheduler writes h_tok / h_pos / h_prompt and reads h_next.
    int *h_tok, *h_pos, *h_next;    // [S]
    int *h_prompt;                  // [S, Tc]   slot s's prompt, for its prefill

    // Device side.
    int *d_tok, *d_pos, *d_next;    // [S]
    int *d_prompt;                  // [S, Tc]

    // Decode workspace, S rows. One set for all layers: inference keeps nothing per layer but the cache.
    half *X, *A, *QKV, *O, *U, *Mn, *G, *dgelu;     // [S, D], [S, D], [S, 3D], [S, D], [S, D], [S, D], [S, F], [S, F]
    float *mu, *rs;                                 // [S]
    half *logits;                                   // [S, Vp]

    // Prefill workspace, Tc rows.
    half *pX, *pA, *pQKV, *pO, *pU, *pMn, *pG, *pdgelu;
    float *pmu, *prs, *plse;                        // [Tc], [Tc], [H, Tc]

    std::vector<void*> owned;
};

Engine engine_create(const Model& mdl, const int S, const int Tc, cudaStream_t stream) {
    const ModelConfig& c = mdl.cfg;
    const int D = c.D, F = c.F;

    if ((S % 128 != 0) || (Tc % 128 != 0) || (Tc > c.Tmax) || (Tc > fwd_attn_dec::DEC_MAX_T)) {
        fprintf(stderr, "engine_create: S and Tc must be multiples of 128, Tc at most Tmax\n");
        exit(1);
    }

    Engine e;
    e.mdl = &mdl;
    e.stream = stream;
    e.S = S;
    e.Tc = Tc;

    e.cache.resize(c.L);
    for (int l = 0; l < c.L; ++l) {
        e.owned.push_back(e.cache[l] = static_cast<half*>(dev_zeros(sizeof(half) * (size_t)S * Tc * 2 * D)));
    }

    CK(cudaMallocHost(&e.h_tok, sizeof(int) * S));
    CK(cudaMallocHost(&e.h_pos, sizeof(int) * S));
    CK(cudaMallocHost(&e.h_next, sizeof(int) * S));
    CK(cudaMallocHost(&e.h_prompt, sizeof(int) * (size_t)S * Tc));
    for (int s = 0; s < S; ++s) { e.h_tok[s] = 0; e.h_pos[s] = 0; e.h_next[s] = 0; }
    for (size_t i = 0; i < (size_t)S * Tc; ++i) { e.h_prompt[i] = 0; }

    e.owned.push_back(e.d_tok    = static_cast<int*>(dev_zeros(sizeof(int) * S)));
    e.owned.push_back(e.d_pos    = static_cast<int*>(dev_zeros(sizeof(int) * S)));
    e.owned.push_back(e.d_next   = static_cast<int*>(dev_zeros(sizeof(int) * S)));
    e.owned.push_back(e.d_prompt = static_cast<int*>(dev_zeros(sizeof(int) * (size_t)S * Tc)));

    const size_t SD = sizeof(half) * (size_t)S * D;
    const size_t SF = sizeof(half) * (size_t)S * F;
    e.owned.push_back(e.X      = static_cast<half*>(dev_zeros(SD)));
    e.owned.push_back(e.A      = static_cast<half*>(dev_zeros(SD)));
    e.owned.push_back(e.QKV    = static_cast<half*>(dev_zeros(3 * SD)));
    e.owned.push_back(e.O      = static_cast<half*>(dev_zeros(SD)));
    e.owned.push_back(e.U      = static_cast<half*>(dev_zeros(SD)));
    e.owned.push_back(e.Mn     = static_cast<half*>(dev_zeros(SD)));
    e.owned.push_back(e.G      = static_cast<half*>(dev_zeros(SF)));
    e.owned.push_back(e.dgelu  = static_cast<half*>(dev_zeros(SF)));
    e.owned.push_back(e.mu     = static_cast<float*>(dev_zeros(sizeof(float) * S)));
    e.owned.push_back(e.rs     = static_cast<float*>(dev_zeros(sizeof(float) * S)));
    e.owned.push_back(e.logits = static_cast<half*>(dev_zeros(sizeof(half) * (size_t)S * c.Vp)));

    const size_t TD = sizeof(half) * (size_t)Tc * D;
    const size_t TF = sizeof(half) * (size_t)Tc * F;
    e.owned.push_back(e.pX     = static_cast<half*>(dev_zeros(TD)));
    e.owned.push_back(e.pA     = static_cast<half*>(dev_zeros(TD)));
    e.owned.push_back(e.pQKV   = static_cast<half*>(dev_zeros(3 * TD)));
    e.owned.push_back(e.pO     = static_cast<half*>(dev_zeros(TD)));
    e.owned.push_back(e.pU     = static_cast<half*>(dev_zeros(TD)));
    e.owned.push_back(e.pMn    = static_cast<half*>(dev_zeros(TD)));
    e.owned.push_back(e.pG     = static_cast<half*>(dev_zeros(TF)));
    e.owned.push_back(e.pdgelu = static_cast<half*>(dev_zeros(TF)));
    e.owned.push_back(e.pmu    = static_cast<float*>(dev_zeros(sizeof(float) * Tc)));
    e.owned.push_back(e.prs    = static_cast<float*>(dev_zeros(sizeof(float) * Tc)));
    e.owned.push_back(e.plse   = static_cast<float*>(dev_zeros(sizeof(float) * (size_t)c.H * Tc)));

    return e;
}

void engine_free(Engine& e) {
    for (size_t i = 0; i < e.owned.size(); ++i) { CK(cudaFree(e.owned[i])); }
    e.owned.clear();
    CK(cudaFreeHost(e.h_tok)); CK(cudaFreeHost(e.h_pos)); CK(cudaFreeHost(e.h_next)); CK(cudaFreeHost(e.h_prompt));
}

// Fills cache rows 0 .. n-1 of `slot` from n tokens (1 <= n <= Tc). Queues work, does not wait.
//
// The forward kernels want a multiple of 128 rows, so the sequence is padded with token 0 up to
// T. That is harmless: attention is causal, so the padding rows cannot reach the n real ones,
// and only the n real rows are copied into the cache.
//
// The last layer stops after its QKV: K and V are all the cache needs from it.
void engine_prefill(Engine& e, const int slot, const int* tokens, const int n) {
    const Model& m = *e.mdl;
    const ModelConfig& c = m.cfg;
    const int D = c.D, F = c.F, H = c.H;
    const int T = ((n + 127) / 128) * 128;
    cudaStream_t st = e.stream;

    // The pinned row belongs to this slot until the slot is handed to another request, which
    // only happens after a later synchronisation: it is safe to queue the copy.
    int* h_row = e.h_prompt + (size_t)slot * e.Tc;
    int* d_row = e.d_prompt + (size_t)slot * e.Tc;
    for (int i = 0; i < T; ++i) { h_row[i] = (i < n) ? tokens[i] : 0; }
    CK(cudaMemcpyAsync(d_row, h_row, sizeof(int) * T, cudaMemcpyHostToDevice, st));

    CK(fwd_emb::embedding_fwd_launcher(d_row, m.wte, m.wpe, e.pX, T, T, D, st));
    fwd_ln::layerNorm2d_fwd_launcher(e.pX, m.bp[0].phi1, m.bp[0].beta1, e.pA, e.pmu, e.prs, T, D, st);

    for (int l = 0; l < c.L; ++l) {
        const BlockParams& p = m.bp[l];

        CK(fwd_gemm::gemm_bias_launcher(e.pA, p.Wqkv, p.bqkv, e.pQKV, T, D, 3 * D, st));

        // Columns D .. 3D of rows 0 .. n-1 (K | V) -> this slot's cache. A strided copy:
        // source rows are 3D halves apart, cache rows 2D.
        CK(cudaMemcpy2DAsync(e.cache[l] + (size_t)slot * e.Tc * 2 * D, sizeof(half) * 2 * D,
                             e.pQKV + D, sizeof(half) * 3 * D,
                             sizeof(half) * 2 * D, n, cudaMemcpyDeviceToDevice, st));

        if (l == c.L - 1) { break; }

        CK(fwd_attn::attention_launcher(e.pQKV, e.pO, e.plse, 1, T, H, st));
        CK(fwd_gemm::gemm_bias_launcher(e.pO, p.Wo, p.bo, e.pU, T, D, D, st));

        // The residual stream is updated in place: nothing needs the old one at inference.
        fwd_resln::residual_layernorm_fwd_launcher(e.pX, e.pU, p.phi2, p.beta2, e.pX, e.pMn, e.pmu, e.prs, T, D, st);

        CK(fwd_gemm::gemm_bias_gelu_launcher(e.pMn, p.W1, p.b1, e.pG, e.pdgelu, T, D, F, st));
        CK(fwd_gemm::gemm_bias_launcher(e.pG, p.W2, p.b2, e.pU, T, F, D, st));

        fwd_resln::residual_layernorm_fwd_launcher(e.pX, e.pU, p.phi3, p.beta3, e.pX, e.pA, e.pmu, e.prs, T, D, st);
    }

    CK(cudaGetLastError());
}

// One decode step for every slot, from h_tok / h_pos. Queues work, does not wait: when the
// stream has drained, h_next holds the sampled tokens and e.logits the logits they came from.
void engine_decode(Engine& e, const float temperature, const unsigned int seed) {
    const Model& m = *e.mdl;
    const ModelConfig& c = m.cfg;
    const int D = c.D, F = c.F, H = c.H;
    const int S = e.S;
    cudaStream_t st = e.stream;

    CK(cudaMemcpyAsync(e.d_tok, e.h_tok, sizeof(int) * S, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(e.d_pos, e.h_pos, sizeof(int) * S, cudaMemcpyHostToDevice, st));

    CK(fwd_emb::embedding_fwd_at_launcher(e.d_tok, e.d_pos, m.wte, m.wpe, e.X, S, D, st));
    fwd_ln::layerNorm2d_fwd_launcher(e.X, m.bp[0].phi1, m.bp[0].beta1, e.A, e.mu, e.rs, S, D, st);

    for (int l = 0; l < c.L; ++l) {
        const BlockParams& p = m.bp[l];

        CK(fwd_gemm::gemm_bias_launcher(e.A, p.Wqkv, p.bqkv, e.QKV, S, D, 3 * D, st));
        CK(fwd_attn_dec::attention_decode_launcher(e.QKV, e.cache[l], e.d_pos, e.O, S, H, e.Tc, D, st));
        CK(fwd_gemm::gemm_bias_launcher(e.O, p.Wo, p.bo, e.U, S, D, D, st));

        fwd_resln::residual_layernorm_fwd_launcher(e.X, e.U, p.phi2, p.beta2, e.X, e.Mn, e.mu, e.rs, S, D, st);

        CK(fwd_gemm::gemm_bias_gelu_launcher(e.Mn, p.W1, p.b1, e.G, e.dgelu, S, D, F, st));
        CK(fwd_gemm::gemm_bias_launcher(e.G, p.W2, p.b2, e.U, S, F, D, st));

        fwd_resln::residual_layernorm_fwd_launcher(e.X, e.U, p.phi3, p.beta3, e.X, e.A, e.mu, e.rs, S, D, st);
    }

    CK(bwd_inp::gemm_bwd_inp_launcher(e.A, m.wte, e.logits, S, D, c.Vp, st));                   // logits = A wte^T
    CK(fwd_sample::sample_tokens_launcher(e.logits, e.d_next, S, c.V, c.Vp, temperature, seed, st));

    CK(cudaMemcpyAsync(e.h_next, e.d_next, sizeof(int) * S, cudaMemcpyDeviceToHost, st));
    CK(cudaGetLastError());
}


// ---------------------------------------------------------------------------------------
// The scheduler: a queue of requests served through the slots
// ---------------------------------------------------------------------------------------

struct Request {
    std::vector<int> prompt;
    int max_new;                // the length limit of the answer
    int generated;
    double t_first, t_done;     // seconds after the queue opened
};

struct QueueStats {
    double seconds;
    long long tokens;           // generated
    int steps;                  // decode steps
    double occupancy;           // mean fraction of slots doing useful work per step
    double mean_first, mean_done, max_done;
};

// Serves the whole queue (every request is waiting from time 0).
//
// continuous = true:   a slot is refilled from the queue the moment its request finishes.
// continuous = false:  static batching, a new batch is only admitted when EVERY slot is free,
//                      so a batch lasts as long as its longest request.
//
// A request stops when it samples the end-of-text token, reaches its own length limit, or
// fills its cache.
QueueStats run_queue(Engine& e, std::vector<Request>& reqs, const bool continuous, const float temperature, const int eos) {
    const int S = e.S;
    const int R = (int)reqs.size();

    std::vector<int> owner(S, -1);      // which request a slot is serving, -1 = free
    int next_req = 0, active = 0, steps = 0;
    long long tokens = 0, slot_steps = 0;

    for (int s = 0; s < S; ++s) { e.h_tok[s] = 0; e.h_pos[s] = 0; }
    for (int r = 0; r < R; ++r) { reqs[r].generated = 0; reqs[r].t_first = 0.0; reqs[r].t_done = 0.0; }

    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    while (true) {
        // ---- admit: prefill all but the last prompt token, the last one goes to decode ----
        if (continuous || (active == 0)) {
            for (int s = 0; (s < S) && (next_req < R); ++s) {
                if (owner[s] >= 0) { continue; }

                const Request& r = reqs[next_req];
                const int P = (int)r.prompt.size();

                if (P > 1) { engine_prefill(e, s, r.prompt.data(), P - 1); }
                e.h_tok[s] = r.prompt[P - 1];
                e.h_pos[s] = P - 1;

                owner[s] = next_req++;
                ++active;
            }
        }

        if (active == 0) { break; }

        // ---- one token for every slot ----
        engine_decode(e, temperature, 977u * (unsigned int)steps + (continuous ? 1u : 2u));
        CK(cudaStreamSynchronize(e.stream));

        ++steps;
        slot_steps += active;
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // ---- hand out the tokens, retire what is finished ----
        for (int s = 0; s < S; ++s) {
            if (owner[s] < 0) { continue; }

            Request& r = reqs[owner[s]];
            const int tok = e.h_next[s];

            ++r.generated;
            ++tokens;
            if (r.generated == 1) { r.t_first = now; }

            if ((tok == eos) || (r.generated >= r.max_new) || (e.h_pos[s] + 1 >= e.Tc)) {
                r.t_done = now;
                owner[s] = -1;
                --active;
                e.h_tok[s] = 0;         // an idle slot decodes token 0 at position 0
                e.h_pos[s] = 0;
            } else {
                e.h_tok[s] = tok;
                e.h_pos[s] += 1;
            }
        }
    }

    QueueStats st;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st.tokens = tokens;
    st.steps = steps;
    st.occupancy = (steps > 0) ? (double)slot_steps / ((double)steps * S) : 0.0;
    st.mean_first = 0.0; st.mean_done = 0.0; st.max_done = 0.0;
    for (int r = 0; r < R; ++r) {
        st.mean_first += reqs[r].t_first / R;
        st.mean_done  += reqs[r].t_done / R;
        st.max_done = std::max(st.max_done, reqs[r].t_done);
    }
    return st;
}


// ---------------------------------------------------------------------------------------
// The inference run. Left out when a test includes this file (GPT2_NO_MAIN defined by it).
//
//     inference.exe
//
// GPT-2 medium with 128 slots: step timings, then a queue of simulated requests served with
// continuous batching and, for comparison, with static batching.
// The weights are random (there is no loader for the pretrained ones yet), so the text is
// noise; what runs and is timed is the machinery.
// ---------------------------------------------------------------------------------------
#ifdef INFERENCE_OWNS_MAIN

int main() {
    CK(cudaFree(nullptr));
    CK(cudaProfilerStop());

    const BlockStreams st = make_streams(false);    // inference is one chain: one stream

    ModelConfig cfg;
    cfg.L = 24; cfg.H = 16; cfg.D = 1024; cfg.F = 4096; cfg.V = 50257; cfg.Vp = 50304; cfg.Tmax = 1024;

    const int S = 128, Tc = 512;
    const int EOS = 50256;

    printf("GPT-2 medium (random weights): L=%d, D=%d, V=%d;  %d slots, cache of %d tokens per slot\n", cfg.L, cfg.D, cfg.V, S, Tc);

    size_t free_before = 0, free_after = 0, total = 0;
    CK(cudaMemGetInfo(&free_before, &total));

    Model mdl = model_create(cfg, false);
    model_init_gpt2(mdl, 1u);
    model_free_master(mdl);
    Engine e = engine_create(mdl, S, Tc, st.main);

    CK(cudaMemGetInfo(&free_after, &total));
    printf("  %.2f GB of device memory: %.2f GB of half weights, %.2f GB of KV cache, the rest workspace\n",
           (free_before - free_after) / 1073741824.0, mdl.n_params * 2.0 / 1073741824.0, (double)cfg.L * S * Tc * 2 * cfg.D * 2.0 / 1073741824.0);

    uint32_t seed = 4242u;

    // ---- step timings ----
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    float ms = 0.0f;

    // A decode step with every slot at the same position p: each attends to p + 1 cached tokens.
    const int positions[4] = { 0, 127, 255, 511 };
    for (int pi = 0; pi < 4; ++pi) {
        for (int s = 0; s < S; ++s) {
            seed = seed * 1664525u + 1013904223u;
            e.h_tok[s] = (int)((seed >> 8) % (uint32_t)cfg.V);
            e.h_pos[s] = positions[pi];
        }

        const int RUNS = 20;
        for (int i = 0; i < 3; ++i) { engine_decode(e, 1.0f, i); }
        CK(cudaEventRecord(e0, st.main));
        for (int i = 0; i < RUNS; ++i) { engine_decode(e, 1.0f, i); }
        CK(cudaEventRecord(e1, st.main));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("  decode step, %d slots, %3d cached tokens each: %6.2f ms   = %6.0f tokens/s\n", S, positions[pi] + 1, ms / RUNS, S * 1000.0 * RUNS / ms);
    }

    // Prefill of one request.
    std::vector<int> some(Tc);
    for (int i = 0; i < Tc; ++i) {
        seed = seed * 1664525u + 1013904223u;
        some[i] = (int)((seed >> 8) % (uint32_t)cfg.V);
    }
    const int lengths[3] = { 128, 256, 512 };
    for (int li = 0; li < 3; ++li) {
        const int RUNS = 10;
        engine_prefill(e, 0, some.data(), lengths[li]);
        CK(cudaEventRecord(e0, st.main));
        for (int i = 0; i < RUNS; ++i) { engine_prefill(e, 0, some.data(), lengths[li]); }
        CK(cudaEventRecord(e1, st.main));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("  prefill, one request of %3d tokens:              %6.2f ms   = %6.0f tokens/s\n", lengths[li], ms / RUNS, lengths[li] * 1000.0 * RUNS / ms);
    }

    // ---- simulated queries ----
    // Prompts of 8 .. 200 tokens. Answer lengths are what makes batching interesting: most are
    // short, some are long (70%: 8 .. 48 tokens, 30%: 128 .. 300).
    const int R = 600;
    std::vector<Request> reqs(R);
    long long prompt_tokens = 0;
    for (int r = 0; r < R; ++r) {
        seed = seed * 1664525u + 1013904223u;
        const int P = 8 + (int)((seed >> 8) % 193u);

        reqs[r].prompt.resize(P);
        for (int i = 0; i < P; ++i) {
            seed = seed * 1664525u + 1013904223u;
            reqs[r].prompt[i] = (int)((seed >> 8) % (uint32_t)cfg.V);
        }

        seed = seed * 1664525u + 1013904223u;
        const bool is_short = ((seed >> 8) % 10u) < 7u;
        seed = seed * 1664525u + 1013904223u;
        reqs[r].max_new = is_short ? 8 + (int)((seed >> 8) % 41u) : 128 + (int)((seed >> 8) % 173u);

        prompt_tokens += P;
    }
    printf("  %d simulated requests, all queued at time 0: %lld prompt tokens; answers 8 .. 48 tokens (70%%) or 128 .. 300 (30%%)\n", R, prompt_tokens);

    int bad = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const bool continuous = (mode == 0);
        const QueueStats s = run_queue(e, reqs, continuous, 1.0f, EOS);

        int eos_stops = 0;
        for (int r = 0; r < R; ++r) { if (reqs[r].generated < reqs[r].max_new) { ++eos_stops; } }

        printf("  %s batching:\n", continuous ? "continuous" : "static    ");
        printf("    %lld tokens generated in %.2f s = %.0f tokens/s;  %d decode steps, slots %.0f%% occupied\n",
               s.tokens, s.seconds, s.tokens / s.seconds, s.steps, 100.0 * s.occupancy);
        printf("    time to first token: mean %.2f s;  time to finish: mean %.2f s, last %.2f s;  %d requests stopped early on end-of-text\n",
               s.mean_first, s.mean_done, s.max_done, eos_stops);

        // Every request must have produced something and never more than its limit.
        for (int r = 0; r < R; ++r) { if ((reqs[r].generated < 1) || (reqs[r].generated > reqs[r].max_new)) { ++bad; } }
    }
    if (bad != 0) { printf("  FAIL: %d requests with a wrong token count\n", bad); }

    engine_free(e);
    model_free(mdl);
    return bad == 0 ? 0 : 1;
}

#endif

#endif   // GPT2_INFERENCE_CU
