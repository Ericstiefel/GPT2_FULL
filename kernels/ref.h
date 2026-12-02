// CPU reference in double precision, written from the formulas and not from the kernels, plus
// the plumbing the tests share (random inputs, upload / fetch, compare).
// Include after training.cu (uses CK and the CUDA headers).

#pragma once

typedef std::vector<double> dvec;

// C [M, N] = A [M, K] * B [K, N] + bias [N]
static void ref_linear(const dvec& A, const dvec& Bm, const dvec& bias, dvec& C, const int M, const int K, const int N) {
    C.assign((size_t)M * N, 0.0);
    #pragma omp parallel for
    for (int i = 0; i < M; ++i) {
        double* c = &C[(size_t)i * N];
        for (int n = 0; n < N; ++n) { c[n] = bias[n]; }
        for (int k = 0; k < K; ++k) {
            const double x = A[(size_t)i * K + k];
            const double* b = &Bm[(size_t)k * N];
            for (int n = 0; n < N; ++n) { c[n] += x * b[n]; }
        }
    }
}

// dX [M, N] = dY [M, K] * W^T,  W [N, K]
static void ref_linear_bwd_inp(const dvec& dY, const dvec& W, dvec& dX, const int M, const int K, const int N) {
    dX.assign((size_t)M * N, 0.0);
    #pragma omp parallel for
    for (int i = 0; i < M; ++i) {
        const double* y = &dY[(size_t)i * K];
        for (int n = 0; n < N; ++n) {
            const double* w = &W[(size_t)n * K];
            double t = 0.0;
            for (int k = 0; k < K; ++k) { t += y[k] * w[k]; }
            dX[(size_t)i * N + n] = t;
        }
    }
}

// dW [M, N] = X^T * dY,  X [K, M],  dY [K, N];   db [N] = column sums of dY
static void ref_linear_bwd_weight(const dvec& X, const dvec& dY, dvec& dW, dvec& db, const int M, const int K, const int N) {
    dW.assign((size_t)M * N, 0.0);
    db.assign(N, 0.0);
    #pragma omp parallel for
    for (int m = 0; m < M; ++m) {
        double* w = &dW[(size_t)m * N];
        for (int k = 0; k < K; ++k) {
            const double x = X[(size_t)k * M + m];
            const double* y = &dY[(size_t)k * N];
            for (int n = 0; n < N; ++n) { w[n] += x * y[n]; }
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) { db[n] += dY[(size_t)k * N + n]; }
    }
}

// y = (x - mu) * rs * phi + beta per row, biased variance, eps = 1e-5
static void ref_ln(const dvec& x, const dvec& phi, const dvec& beta, dvec& y, dvec& mu, dvec& rs, const int M, const int N) {
    y.assign((size_t)M * N, 0.0); mu.assign(M, 0.0); rs.assign(M, 0.0);
    for (int r = 0; r < M; ++r) {
        double s = 0.0, s2 = 0.0;
        for (int c = 0; c < N; ++c) { const double v = x[(size_t)r * N + c]; s += v; s2 += v * v; }
        const double m = s / N;
        const double q = 1.0 / sqrt(s2 / N - m * m + 1e-5);
        mu[r] = m; rs[r] = q;
        for (int c = 0; c < N; ++c) { y[(size_t)r * N + c] = (x[(size_t)r * N + c] - m) * q * phi[c] + beta[c]; }
    }
}

// dx_acc += LayerNorm backward of dy;  dphi, dbeta are overwritten.
static void ref_ln_bwd(const dvec& x, const dvec& mu, const dvec& rs, const dvec& phi, const dvec& dy, dvec& dx_acc, dvec& dphi, dvec& dbeta, const int M, const int N) {
    dphi.assign(N, 0.0); dbeta.assign(N, 0.0);
    dvec gp(N), xh(N);
    for (int r = 0; r < M; ++r) {
        double mg = 0.0, mgx = 0.0;
        for (int c = 0; c < N; ++c) {
            const double g = dy[(size_t)r * N + c];
            xh[c] = (x[(size_t)r * N + c] - mu[r]) * rs[r];
            gp[c] = g * phi[c];
            mg += gp[c]; mgx += gp[c] * xh[c];
            dphi[c] += g * xh[c]; dbeta[c] += g;
        }
        mg /= N; mgx /= N;
        for (int c = 0; c < N; ++c) { dx_acc[(size_t)r * N + c] += rs[r] * (gp[c] - mg - xh[c] * mgx); }
    }
}

// Causal attention over qkv [B*T, 3D]. With dO == nullptr: writes O. Otherwise: writes dqkv = dQ | dK | dV.
static void ref_attention(const dvec& qkv, const dvec* dO, dvec& result, const int B, const int T, const int H, const int d) {
    const int D = H * d;
    const double scale = 1.0 / sqrt((double)d);
    result.assign((size_t)B * T * (dO ? 3 * D : D), 0.0);

    #pragma omp parallel for
    for (int bh = 0; bh < B * H; ++bh) {
        const int b = bh / H, h = bh % H;
        dvec p(T), dp(T);
        for (int i = 0; i < T; ++i) {
            const double* q = &qkv[((size_t)b * T + i) * 3 * D + h * d];

            double row_max = -1e300;
            for (int j = 0; j <= i; ++j) {
                const double* k = &qkv[((size_t)b * T + j) * 3 * D + D + h * d];
                double s = 0.0;
                for (int x = 0; x < d; ++x) { s += q[x] * k[x]; }
                p[j] = s * scale;
                if (p[j] > row_max) { row_max = p[j]; }
            }
            double row_sum = 0.0;
            for (int j = 0; j <= i; ++j) { p[j] = exp(p[j] - row_max); row_sum += p[j]; }
            for (int j = 0; j <= i; ++j) { p[j] /= row_sum; }

            if (!dO) {
                double* o = &result[((size_t)b * T + i) * D + h * d];
                for (int j = 0; j <= i; ++j) {
                    const double* v = &qkv[((size_t)b * T + j) * 3 * D + 2 * D + h * d];
                    for (int x = 0; x < d; ++x) { o[x] += p[j] * v[x]; }
                }
            } else {
                const double* g = &(*dO)[((size_t)b * T + i) * D + h * d];
                double a = 0.0;
                for (int j = 0; j <= i; ++j) {
                    const double* v = &qkv[((size_t)b * T + j) * 3 * D + 2 * D + h * d];
                    double t = 0.0;
                    for (int x = 0; x < d; ++x) { t += g[x] * v[x]; }
                    dp[j] = t;
                    a += p[j] * t;
                }
                double* dq = &result[((size_t)b * T + i) * 3 * D + h * d];
                for (int j = 0; j <= i; ++j) {
                    const double* k = &qkv[((size_t)b * T + j) * 3 * D + D + h * d];
                    double* dk = &result[((size_t)b * T + j) * 3 * D + D + h * d];
                    double* dv = dk + D;
                    const double ds = p[j] * (dp[j] - a) * scale;
                    for (int x = 0; x < d; ++x) {
                        dq[x] += ds * k[x];
                        dk[x] += ds * q[x];
                        dv[x] += p[j] * g[x];
                    }
                }
            }
        }
    }
}


// ---------------------------------------------------------------------------------------
// One block, cut where the maths cuts it: LN1 .. X2. (The GPU cuts one LayerNorm later, see training.cu, section 1.)
// ---------------------------------------------------------------------------------------

struct RefBlockParams { dvec phi1, beta1, Wqkv, bqkv, Wo, bo, phi2, beta2, W1, b1, W2, b2; };
struct RefBlockActs   { dvec A, mu1, rs1, QKV, O, U, X1, Mn, mu2, rs2, Z, G, R, X2; };
struct RefBlockGrads  {
    dvec dphi1, dbeta1, dWqkv, dbqkv, dWo, dbo, dphi2, dbeta2, dW1, db1, dW2, db2;      // parameters
    dvec dZ, dMn, dO, dQKV, dA;                                                         // activations
};

static const double REF_GELU_C = 0.7978845608028654, REF_GELU_A = 0.044715;

static void ref_block_forward(const RefBlockParams& p, const dvec& X0, RefBlockActs& a, const int B, const int T, const int H, const int D, const int F) {
    const int N = B * T;

    ref_ln(X0, p.phi1, p.beta1, a.A, a.mu1, a.rs1, N, D);
    ref_linear(a.A, p.Wqkv, p.bqkv, a.QKV, N, D, 3 * D);
    ref_attention(a.QKV, nullptr, a.O, B, T, H, D / H);
    ref_linear(a.O, p.Wo, p.bo, a.U, N, D, D);

    a.X1.resize((size_t)N * D);
    for (size_t i = 0; i < a.X1.size(); ++i) { a.X1[i] = X0[i] + a.U[i]; }
    ref_ln(a.X1, p.phi2, p.beta2, a.Mn, a.mu2, a.rs2, N, D);

    ref_linear(a.Mn, p.W1, p.b1, a.Z, N, D, F);
    a.G.resize(a.Z.size());
    for (size_t i = 0; i < a.Z.size(); ++i) { const double z = a.Z[i]; a.G[i] = 0.5 * z * (1.0 + tanh(REF_GELU_C * (z + REF_GELU_A * z * z * z))); }
    ref_linear(a.G, p.W2, p.b2, a.R, N, F, D);

    a.X2.resize((size_t)N * D);
    for (size_t i = 0; i < a.X2.size(); ++i) { a.X2[i] = a.X1[i] + a.R[i]; }
}

// dres: dX2 on entry, dX0 on exit.
static void ref_block_backward(const RefBlockParams& p, const dvec& X0, const RefBlockActs& a, dvec& dres, RefBlockGrads& g, const int B, const int T, const int H, const int D, const int F) {
    const int N = B * T;

    ref_linear_bwd_weight(a.G, dres, g.dW2, g.db2, F, N, D);
    ref_linear_bwd_inp(dres, p.W2, g.dZ, N, D, F);                                              // dG, then * gelu'
    for (size_t i = 0; i < g.dZ.size(); ++i) {
        const double z = a.Z[i];
        const double th = tanh(REF_GELU_C * (z + REF_GELU_A * z * z * z));
        g.dZ[i] *= 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * REF_GELU_C * (1.0 + 3.0 * REF_GELU_A * z * z);
    }

    ref_linear_bwd_weight(a.Mn, g.dZ, g.dW1, g.db1, D, N, F);
    ref_linear_bwd_inp(g.dZ, p.W1, g.dMn, N, F, D);

    ref_ln_bwd(a.X1, a.mu2, a.rs2, p.phi2, g.dMn, dres, g.dphi2, g.dbeta2, N, D);               // dres = dX1

    ref_linear_bwd_weight(a.O, dres, g.dWo, g.dbo, D, N, D);
    ref_linear_bwd_inp(dres, p.Wo, g.dO, N, D, D);

    ref_attention(a.QKV, &g.dO, g.dQKV, B, T, H, D / H);

    ref_linear_bwd_weight(a.A, g.dQKV, g.dWqkv, g.dbqkv, D, N, 3 * D);
    ref_linear_bwd_inp(g.dQKV, p.Wqkv, g.dA, N, 3 * D, D);

    ref_ln_bwd(X0, a.mu1, a.rs1, p.phi1, g.dA, dres, g.dphi1, g.dbeta1, N, D);                  // dres = dX0
}


// ---------------------------------------------------------------------------------------
// Test plumbing
// ---------------------------------------------------------------------------------------

static uint32_t g_seed = 20261202u;

// n values, uniform in [lo, hi), already rounded to what a half can hold, so the GPU and the
// reference start from exactly the same numbers.
static dvec random_halves(const size_t n, const double lo, const double hi) {
    dvec v(n);
    for (size_t i = 0; i < n; ++i) {
        g_seed = g_seed * 1664525u + 1013904223u;
        const double u = (double)(g_seed >> 8) / 16777216.0;
        v[i] = (double)__half2float(__float2half((float)(lo + (hi - lo) * u)));
    }
    return v;
}

// Copies v (as halves) into device memory that already exists.
static void upload_to(half* d, const dvec& v) {
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) { h[i] = __float2half((float)v[i]); }
    CK(cudaMemcpy(d, h.data(), sizeof(half) * v.size(), cudaMemcpyHostToDevice));
}

static half* upload(const dvec& v) {
    half* d = nullptr;
    CK(cudaMalloc(&d, sizeof(half) * v.size()));
    upload_to(d, v);
    return d;
}

static half* dev_half(const size_t n) {
    half* d = nullptr;
    CK(cudaMalloc(&d, sizeof(half) * n));
    CK(cudaMemset(d, 0, sizeof(half) * n));
    return d;
}

static float* dev_float(const size_t n) {
    float* d = nullptr;
    CK(cudaMalloc(&d, sizeof(float) * n));
    CK(cudaMemset(d, 0, sizeof(float) * n));
    return d;
}

static dvec fetch(const half* d, const size_t n) {
    std::vector<half> h(n);
    CK(cudaMemcpy(h.data(), d, sizeof(half) * n, cudaMemcpyDeviceToHost));
    dvec v(n);
    for (size_t i = 0; i < n; ++i) { v[i] = (double)__half2float(h[i]); }
    return v;
}

static dvec fetch(const float* d, const size_t n) {
    std::vector<float> f(n);
    CK(cudaMemcpy(f.data(), d, sizeof(float) * n, cudaMemcpyDeviceToHost));
    dvec v(n);
    for (size_t i = 0; i < n; ++i) { v[i] = (double)f[i]; }
    return v;
}

// An entry passes if its error is within 2% of its own size plus 2% of the tensor's rms.
// Returns 1 if any entry fails.
static int compare(const char* name, const dvec& ref, const dvec& got) {
    double sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) { sq += ref[i] * ref[i]; }
    const double rms = sqrt(sq / (double)ref.size());

    size_t bad = 0;
    double max_err = 0.0, err_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = fabs(got[i] - ref[i]);
        err_sq += err * err;
        if (err > max_err) { max_err = err; }
        if (!(err <= 2e-2 * fabs(ref[i]) + 2e-2 * rms)) { ++bad; }
    }
    printf("  %-9s %s  %9zu entries, rms %.3e, rms error %.2e (%.2f%% of rms), max error %.2e, %zu out of tolerance\n",
           name, bad == 0 ? "OK  " : "FAIL", ref.size(), rms, sqrt(err_sq / (double)ref.size()), 100.0 * sqrt(err_sq / (double)ref.size()) / rms, max_err, bad);
    return bad == 0 ? 0 : 1;
}
