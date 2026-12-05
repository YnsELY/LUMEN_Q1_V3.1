// q4.inc -- Qwen4-35B-A3B (transformers 5.26 `qwen4_moe`, package "Formic V2") on the Formic core (included at the end of
// formic_core.cpp, after ink.inc). The Qwen3.5 graph (F1) and the Inkling graph are not touched: the Qwen4 model is a Model (so
// every generic entry point -- FV2 build / attach / verify, GPU placement, matrix access, fused decode + GEMV -- works on it)
// extended with its own layers.
//
// State of the port (5 Dec 2026): this file holds the configuration, the layer structure, the LOADER of the package
// (fm_q4_load / fm_q4_free / fm_q4_info) and the first native blocks of the text graph (hyper-connections, injection, MoE:
// fm_q4_hc / fm_q4_inject / fm_q4_moe, and Gated DeltaNet: fm_q4_gdn). The text graph is specified and checked against the PyTorch reference by the NumPy
// oracle formic/q4/ref.py; until the native graph is written here (CPU first, then the CUDA kernels in q4_gpu.inc, same order
// of operations), formic/q4/native.py runs that graph with every E8 linear computed by the fused kernels of this core
// (fm_matrix_gemv: the package stays compressed, weights are decoded during the product). See docs/PLAN_PORTAGE_QWEN4.md.
//
// Package layout (LUMEN_Q1_V3.1/formic_v2, directory `coeur/`): one .fe8 per E8 matrix, named by the Hugging Face parameter
// without `model.language_model.` and `.weight`; routed experts one file per expert (`...mlp.experts.gate_up_proj.<e>`
// [2 * inter, H], rows [0, inter) = gate, [inter, 2 * inter) = up; `...down_proj.<e>` [H, inter]); small tensors as
// `raw.bf16.model.language_model.<param>.raw` (same raw format as Inkling packages: ink_raw reads them).

struct fm_q4_config {
    int32_t hidden, n_layers, vocab, n_heads, n_kv, head_dim, lin_nk, lin_nv, lin_dk, lin_dv, conv_k, n_exp, top_k, inter, shared_inter;
    int32_t hc_count, hc_lowrank, rot_dim, idx_heads, idx_kv, idx_hd, idx_budget, idx_group, ple_layer, ple_embed, ple_conv_k, ple_dil;
    int32_t gate_sigmoid, bf16_flow, pad[3];
    float eps, rope_theta, fpad[6];
    int32_t layer_is_attn[128];
};

// One hyper-connection (Qwen4MoeTextGatedResidual): hc_norm [hc * H], input_mix_weight_down [rank x hc * H] and
// input_mix_weight_up [hc * H x rank] (E8), block_inject_weight [hc x hc * H] (bf16, absent from the final mixer).
struct Q4HC { FE8 *down = nullptr, *up = nullptr; std::vector<float> norm, inject; };
struct Q4Layer {
    bool attn = false, ple = false; int idx = 0;
    Q4HC hca, hcm;
    FE8 *qkv = nullptr, *z = nullptr, *out = nullptr;                          // Gated DeltaNet (linear_attention layers)
    std::vector<float> in_a, in_b, A_log, dt_bias, conv_w, gnorm_w;            // in_proj_a / b [nv x H], conv [C x K], norm [dv]
    FE8 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;                // QSA (full_attention layers); q carries the output gate
    std::vector<float> q_norm, k_norm, idx_qk, idx_qn, idx_kn;                 // indexer: index_qk_proj [(heads + kv) * hd x H]
    FE8 *sg = nullptr, *su = nullptr, *sd = nullptr;                           // shared expert
    std::vector<FE8*> gu, dn;                                                  // routed experts: gate_up [2 * inter x H], down [H x inter]
    std::vector<float> router, shared_gate;                                    // router [n_exp x H], shared_expert_gate [H]
    std::vector<float> ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;   // PLE layer (one layer of the model)
    mutable std::vector<uint64_t> cnt;                                         // expert selections (for the hybrid placement)
};
struct Q4Model : Model {
    fm_q4_config c{};
    std::vector<Q4Layer> L;
    Q4HC mixer;                                                                // hyper_connection_mixer before lm_head
};
static inline Q4Model& Q4(void* p) { return *static_cast<Q4Model*>((Model*)p); }

FM_API int fm_q4_api_version() { return 1; }

FM_API void* fm_q4_load(const char* pkg_dir, const char* cache_dir, const fm_q4_config* cfg, int n_threads, int page_bytes, int check_crc) {
    try {
        auto qm = std::make_unique<Q4Model>(); Q4Model& m = *qm;
        m.pkg = pkg_dir; m.cache = cache_dir; m.c = *cfg; m.graph_enabled = false;     // the Qwen3.5 GPU graph never runs here
        if (page_bytes > 0) m.page_bytes = (uint32_t)page_bytes;
        if (!init_counts(8 * 300)) { set_err("count table"); return nullptr; }
        const fm_q4_config& c = m.c; const int H = c.hidden, HC = c.hc_count * c.hidden;
        if (c.n_layers <= 0 || c.n_layers > 128 || c.head_dim > 512 || c.n_exp > 512 || c.top_k > c.n_exp || c.conv_k < 1 || c.conv_k > 16
            || c.hc_count < 1 || c.hc_count > 8 || c.lin_nv % c.lin_nk || c.n_heads % c.n_kv || c.rot_dim > c.head_dim || c.rot_dim % 2) {
            set_err("unsupported Qwen4 configuration"); return nullptr;
        }
        auto add = [&](const std::string& name, int kind) -> FE8* {
            auto M = std::make_unique<FE8>(); M->name = name; M->path = join_path(m.pkg, name + ".fe8"); M->kind = kind;
            FE8* p = M.get(); m.mats.push_back(std::move(M)); return p;
        };
        const std::string P = "model.language_model.";
        auto raw = [&](const std::string& param, std::vector<float>& dst, size_t expect) { return ink_raw(m.pkg, P + param, dst, expect); };
        auto hc = [&](const std::string& p, Q4HC& h, bool combine) -> bool {
            h.down = add(p + "input_mix_weight_down", K_OTHER); h.up = add(p + "input_mix_weight_up", K_OTHER);
            if (!raw(p + "hc_norm.weight", h.norm, HC)) return false;
            return !combine || raw(p + "block_inject_weight.weight", h.inject, (size_t)c.hc_count * HC);
        };
        m.embed = add("embed_tokens", K_OTHER); m.head = add("lm_head", K_HEAD);
        if (!hc("hyper_connection_mixer.", m.mixer, false)) return nullptr;
        const int KD = c.lin_nk * c.lin_dk, VD = c.lin_nv * c.lin_dv, CD = 2 * KD + VD, QD = c.n_heads * c.head_dim, KVD = c.n_kv * c.head_dim;
        m.L.resize(c.n_layers);
        for (int i = 0; i < c.n_layers; i++) {
            Q4Layer& Ly = m.L[i]; const std::string p = "layers." + std::to_string(i) + ".";
            Ly.idx = i; Ly.attn = c.layer_is_attn[i] != 0; Ly.ple = (i + 1) == c.ple_layer; Ly.cnt.assign(c.n_exp, 0);
            if (!hc(p + "attn_hyper_connection.", Ly.hca, true) || !hc(p + "mlp_hyper_connection.", Ly.hcm, true)) return nullptr;
            if (!Ly.attn) {
                const std::string a = p + "linear_attn.";
                Ly.qkv = add(a + "in_proj_qkv", K_GDN_IN); Ly.z = add(a + "in_proj_z", K_GDN_IN); Ly.out = add(a + "out_proj", K_GDN_OUT);
                if (!raw(a + "in_proj_a.weight", Ly.in_a, (size_t)c.lin_nv * H) || !raw(a + "in_proj_b.weight", Ly.in_b, (size_t)c.lin_nv * H)
                    || !raw(a + "conv1d.weight", Ly.conv_w, (size_t)CD * c.conv_k) || !raw(a + "A_log", Ly.A_log, c.lin_nv)
                    || !raw(a + "dt_bias", Ly.dt_bias, c.lin_nv) || !raw(a + "norm.weight", Ly.gnorm_w, c.lin_dv)) return nullptr;
            } else {
                const std::string a = p + "self_attn.";
                Ly.q = add(a + "q_proj", K_ATTN_QKV); Ly.k = add(a + "k_proj", K_ATTN_QKV); Ly.v = add(a + "v_proj", K_ATTN_QKV); Ly.o = add(a + "o_proj", K_ATTN_O);
                if (!raw(a + "q_norm.weight", Ly.q_norm, c.head_dim) || !raw(a + "k_norm.weight", Ly.k_norm, c.head_dim)
                    || !raw(a + "indexer.index_qk_proj.weight", Ly.idx_qk, (size_t)(c.idx_heads + c.idx_kv) * c.idx_hd * H)
                    || !raw(a + "indexer.q_layernorm.weight", Ly.idx_qn, c.idx_hd) || !raw(a + "indexer.k_layernorm.weight", Ly.idx_kn, c.idx_hd)) return nullptr;
            }
            const std::string e = p + "mlp.";
            Ly.sg = add(e + "shared_expert.gate_proj", K_MLP_GU); Ly.su = add(e + "shared_expert.up_proj", K_MLP_GU); Ly.sd = add(e + "shared_expert.down_proj", K_MLP_DOWN);
            for (int x = 0; x < c.n_exp; x++) {
                Ly.gu.push_back(add(e + "experts.gate_up_proj." + std::to_string(x), K_MLP_GU));
                Ly.dn.push_back(add(e + "experts.down_proj." + std::to_string(x), K_MLP_DOWN));
            }
            if (!raw(e + "gate.weight", Ly.router, (size_t)c.n_exp * H) || !raw(e + "shared_expert_gate.weight", Ly.shared_gate, H)) return nullptr;
            if (Ly.ple) {
                const std::string q = p + "ple.";
                if (!raw(q + "key_proj.weight", Ly.ple_key, (size_t)HC * c.ple_embed) || !raw(q + "value_proj.weight", Ly.ple_value, (size_t)H * c.ple_embed)
                    || !raw(q + "norm_key.weight", Ly.ple_nk, HC) || !raw(q + "norm_query.weight", Ly.ple_nq, HC) || !raw(q + "norm_conv.weight", Ly.ple_nc, HC)
                    || !raw(q + "conv1d.weight", Ly.ple_conv, (size_t)HC * c.ple_conv_k)) return nullptr;
            }
        }
        int nthreads = n_threads > 0 ? n_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        m.pool = std::make_unique<Pool>(nthreads);
        std::vector<std::string> errs(m.mats.size());
        m.pool->run((int)m.mats.size(), [&](int i, int) { if (!parse_fe8(*m.mats[i], check_crc != 0)) errs[i] = g_err; });
        for (auto& e : errs) if (!e.empty()) { set_err(e); return nullptr; }
        auto expect = [&](FE8* M, uint32_t r, uint32_t n) -> bool { if (M->m != r || M->n != n) { set_err("shape mismatch for " + M->name); return false; } return true; };
        auto expect_hc = [&](Q4HC& h) { return expect(h.down, c.hc_lowrank, HC) && expect(h.up, HC, c.hc_lowrank); };
        if (!expect(m.embed, c.vocab, H) || !expect(m.head, c.vocab, H) || !expect_hc(m.mixer)) return nullptr;
        for (auto& Ly : m.L) {
            if (!expect_hc(Ly.hca) || !expect_hc(Ly.hcm)) return nullptr;
            if (!Ly.attn) { if (!expect(Ly.qkv, CD, H) || !expect(Ly.z, VD, H) || !expect(Ly.out, H, VD)) return nullptr; }
            else if (!expect(Ly.q, 2 * QD, H) || !expect(Ly.k, KVD, H) || !expect(Ly.v, KVD, H) || !expect(Ly.o, H, QD)) return nullptr;
            if (!expect(Ly.sg, c.shared_inter, H) || !expect(Ly.su, c.shared_inter, H) || !expect(Ly.sd, H, c.shared_inter)) return nullptr;
            for (int x = 0; x < c.n_exp; x++) if (!expect(Ly.gu[x], 2 * c.inter, H) || !expect(Ly.dn[x], H, c.inter)) return nullptr;
        }
        for (auto& M : m.mats) m.max_n = std::max(m.max_n, M->n);
        m.ubuf.assign(nthreads, std::vector<int32_t>(m.max_n + 8)); m.wbuf.assign(nthreads, std::vector<float>(m.max_n + 8));
        m.wbuf8.assign(nthreads, std::vector<float>((size_t)8 * m.max_n + 8)); m.ubuf8.assign(nthreads, std::vector<int32_t>((size_t)8 * m.max_n + 8));
        double t0 = now_s();
        std::vector<bool> have; load_index(m, have);
        std::vector<int> todo;
        for (size_t i = 0; i < m.mats.size(); i++) {
            FE8& M = *m.mats[i]; uint32_t R = choose_rows_per_page(M, m.page_bytes, &M == m.embed);
            if (!have[i] || M.rows_per_page != R) todo.push_back((int)i); else m.index_loaded++;
        }
        if (!todo.empty()) {
            std::sort(todo.begin(), todo.end(), [&](int x, int y) { return m.mats[x]->stream_len > m.mats[y]->stream_len; });
            std::vector<std::string> e2(todo.size());
            m.pool->run((int)todo.size(), [&](int k, int) { FE8& M = *m.mats[todo[k]]; if (!build_matrix_index(M, choose_rows_per_page(M, m.page_bytes, &M == m.embed))) e2[k] = g_err; });
            for (auto& e : e2) if (!e.empty()) { set_err(e); return nullptr; }
            m.index_built = (int)todo.size();
            if (!save_index(m)) return nullptr;
        }
        m.index_build_s = now_s() - t0;
        for (auto& M : m.mats) m.index_bytes += M->pages.size() * sizeof(DecState);
        return static_cast<Model*>(qm.release());
    } catch (const std::exception& ex) { set_err(std::string("exception: ") + ex.what()); return nullptr; }
}

FM_API void fm_q4_free(void* p) {
    if (!p) return;
    Q4Model* m = &Q4(p);
    if (m->gpu) { fm_gpu_setup(p, 0, 0, 0, 0); delete m->gpu; m->gpu = nullptr; }
    delete m;
}

// ------------------------------------------------------------------------------------------------ native blocks (CPU)
// First blocks of the native text graph, each the transcription of the oracle formic/q4/ref.py (same operations, same rounding
// points; exponentials = the portable fm_expf of the core, so that the CUDA kernels to come can be bit-identical). The caller
// holds the states: formic/q4/native.py calls these blocks in place of the NumPy blocks. To come here: QSA attention + indexer,
// PLE layer, states owned by the core, then fm_q4_forward.

// Y[t * ldy + r] = bf16(W[r] . X[t]) for a small dense bf16 matrix held as fp32 (n % 8 == 0)
static void q4_dense(Q4Model& m, const float* W, int rows, int n, const float* X, int ldx, int T, float* Y, int ldy) {
    auto task = [&](int r, int) { for (int t = 0; t < T; t++) Y[(size_t)t * ldy + r] = bf16r(dot_f32(W + (size_t)r * n, X + (size_t)t * ldx, n)); };
    if ((double)rows * n * T < 262144.0) for (int r = 0; r < rows; r++) task(r, 0); else m.pool->run(rows, task);
}

// Qwen4MoeTextGatedResidual. X [T x hc * H] -> mixed [T x H], inj [T x hc] (null for the final mixer, which has no injection).
static void q4_hc(Q4Model& m, const Q4HC& h, const float* X, int T, float* mixed, float* inj) {
    const fm_q4_config& c = m.c; const int H = c.hidden, hc = c.hc_count, HC = hc * H, R = c.hc_lowrank;
    std::vector<float> hn((size_t)T * HC), d((size_t)T * R), u((size_t)T * HC);
    m.pool->run(T * hc, [&](int k, int) {
        const float* x = X + (size_t)k * H; float* o = hn.data() + (size_t)k * H; const float* w = h.norm.data() + (size_t)(k % hc) * H;
        const float r = 1.0f / sqrtf(sumsq32(x, H) / (float)H + c.eps);
        for (int j = 0; j < H; j++) o[j] = bf16r((x[j] * r) * (1.0f + w[j]));
    });
    LinJob jd{ h.down, hn.data(), HC, d.data(), R }; run_linears(m, &jd, 1, T);
    for (size_t i = 0; i < d.size(); i++) d[i] = bf16r(siluf_(bf16r(d[i] / (float)hc)));
    LinJob ju{ h.up, d.data(), R, u.data(), HC }; run_linears(m, &ju, 1, T);
    m.pool->run(T, [&](int t, int) {
        const float* uu = u.data() + (size_t)t * HC; const float* nn = hn.data() + (size_t)t * HC; float* o = mixed + (size_t)t * H;
        for (int j = 0; j < H; j++) {
            float s = 0.f;
            for (int q = 0; q < hc; q++) s += bf16r(bf16r(sigmoidf_(uu[(size_t)q * H + j])) * nn[(size_t)q * H + j]);
            o[j] = bf16r(s / (float)hc);
        }
    });
    if (inj) {
        q4_dense(m, h.inject.data(), hc, HC, hn.data(), HC, T, inj, hc);
        for (int i = 0; i < T * hc; i++) inj[i] = bf16r(2.0f * bf16r(sigmoidf_(bf16r(inj[i] / (float)hc))));
    }
}

// which: 0 = attention hyper-connection of the layer, 1 = MLP hyper-connection, 2 = final mixer (layer ignored, inj unused)
FM_API int fm_q4_hc(void* p, int layer, int which, const float* X, int T, float* mixed, float* inj) {
    Q4Model& m = Q4(p);
    if (which == 2) { q4_hc(m, m.mixer, X, T, mixed, nullptr); return 0; }
    if (layer < 0 || layer >= m.c.n_layers) { set_err("bad layer"); return -1; }
    q4_hc(m, which ? m.L[layer].hcm : m.L[layer].hca, X, T, mixed, inj); return 0;
}

// out [T x hc * H] = bf16(hyper[t] + bf16(blk[t][j] * inj[t][s])) on every stream s
FM_API int fm_q4_inject(void* p, const float* hyper, const float* blk, const float* inj, int T, float* out) {
    Q4Model& m = Q4(p); const int H = m.c.hidden, hc = m.c.hc_count;
    m.pool->run(T * hc, [&](int k, int) {
        const int t = k / hc, s = k % hc; const float w = inj[(size_t)t * hc + s]; const float* b = blk + (size_t)t * H;
        const float* x = hyper + (size_t)k * H; float* o = out + (size_t)k * H;
        for (int j = 0; j < H; j++) o[j] = bf16r(x[j] + bf16r(b[j] * w));
    });
    return 0;
}

// Qwen4MoeTextSparseMoeBlock of one layer. X [T x H] -> Y [T x H]. idx_out [T x top_k] (may be null): the routed experts, by
// decreasing probability (ties: lowest index). Expert contributions are added in bf16 in increasing expert index, as the
// reference does. wts_out [T x top_k] (may be null): the renormalised bf16 routing weights.
FM_API int fm_q4_moe(void* p, int layer, const float* X, int T, float* Y, int32_t* idx_out, float* wts_out) {
    Q4Model& m = Q4(p); const fm_q4_config& c = m.c;
    if (layer < 0 || layer >= c.n_layers) { set_err("bad layer"); return -1; }
    const Q4Layer& Ly = m.L[layer]; const int H = c.hidden, E = c.n_exp, K = c.top_k, I = c.inter, SI = c.shared_inter;
    // shared expert
    std::vector<float> g((size_t)T * SI), u((size_t)T * SI), sh((size_t)T * H);
    { LinJob j[2] = { { Ly.sg, X, H, g.data(), SI }, { Ly.su, X, H, u.data(), SI } }; run_linears(m, j, 2, T); }
    for (size_t i = 0; i < g.size(); i++) g[i] = bf16r(bf16r(siluf_(g[i])) * u[i]);
    { LinJob j{ Ly.sd, g.data(), SI, sh.data(), H }; run_linears(m, &j, 1, T); }
    // router: softmax in fp32 over the bf16 logits, top-k, weights renormalised then rounded to bf16
    std::vector<float> lg((size_t)T * E), wt((size_t)T * K); std::vector<int32_t> ix((size_t)T * K);
    q4_dense(m, Ly.router.data(), E, H, X, H, T, lg.data(), E);
    for (int t = 0; t < T; t++) {
        float* z = lg.data() + (size_t)t * E; float mx = z[0]; for (int e = 1; e < E; e++) if (z[e] > mx) mx = z[e];
        float sum = 0.f; std::vector<float> pr(E); for (int e = 0; e < E; e++) { pr[e] = fm_expf(z[e] - mx); sum += pr[e]; }
        for (int e = 0; e < E; e++) pr[e] = pr[e] / sum;
        std::vector<char> used(E, 0); float tot = 0.f;
        for (int k = 0; k < K; k++) {
            int best = -1; for (int e = 0; e < E; e++) if (!used[e] && (best < 0 || pr[e] > pr[best])) best = e;
            used[best] = 1; ix[(size_t)t * K + k] = best; wt[(size_t)t * K + k] = pr[best]; tot += pr[best];
        }
        for (int k = 0; k < K; k++) { wt[(size_t)t * K + k] = bf16r(wt[(size_t)t * K + k] / tot); Ly.cnt[ix[(size_t)t * K + k]]++; }
    }
    for (size_t i = 0; i < (size_t)T * H; i++) Y[i] = 0.f;
    std::vector<float> gu, hh, dn, xe;
    for (int e = 0; e < E; e++) {                              // increasing expert index: the order of the bf16 additions
        std::vector<int> tok, pos;
        for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) if (ix[(size_t)t * K + k] == e) { tok.push_back(t); pos.push_back(k); }
        const int Te = (int)tok.size(); if (!Te) continue;
        xe.resize((size_t)Te * H); gu.resize((size_t)Te * 2 * I); hh.resize((size_t)Te * I); dn.resize((size_t)Te * H);
        for (int q = 0; q < Te; q++) memcpy(xe.data() + (size_t)q * H, X + (size_t)tok[q] * H, sizeof(float) * H);
        { LinJob j{ Ly.gu[e], xe.data(), H, gu.data(), 2 * I }; run_linears(m, &j, 1, Te); }
        for (int q = 0; q < Te; q++) for (int i = 0; i < I; i++) hh[(size_t)q * I + i] = bf16r(bf16r(siluf_(gu[(size_t)q * 2 * I + i])) * gu[(size_t)q * 2 * I + I + i]);
        { LinJob j{ Ly.dn[e], hh.data(), I, dn.data(), H }; run_linears(m, &j, 1, Te); }
        for (int q = 0; q < Te; q++) {
            const float w = wt[(size_t)tok[q] * K + pos[q]]; float* y = Y + (size_t)tok[q] * H; const float* d = dn.data() + (size_t)q * H;
            for (int j = 0; j < H; j++) y[j] = bf16r(y[j] + bf16r(d[j] * w));
        }
    }
    std::vector<float> sgv(T); q4_dense(m, Ly.shared_gate.data(), 1, H, X, H, T, sgv.data(), 1);
    for (int t = 0; t < T; t++) {
        const float s = bf16r(sigmoidf_(sgv[t])); float* y = Y + (size_t)t * H; const float* d = sh.data() + (size_t)t * H;
        for (int j = 0; j < H; j++) y[j] = bf16r(y[j] + bf16r(s * d[j]));
    }
    if (idx_out) memcpy(idx_out, ix.data(), sizeof(int32_t) * ix.size());
    if (wts_out) memcpy(wts_out, wt.data(), sizeof(float) * wt.size());
    return 0;
}

// Qwen4MoeTextGatedDeltaNet of one linear_attention layer for T consecutive tokens, with the building blocks of the Qwen3.5
// graph of this core (gdn_conv_act / gdn_conv_push / gdn_gates / gdn_head: same module family, same 16 key heads and 32 value
// heads). Differences handled here: in_proj_a / in_proj_b are small dense bf16 tensors (not E8 matrices), and the gate of the
// output norm is a sigmoid (config `output_gate_type`), where Qwen3.5 has SiLU.
// State of the layer, updated in place: conv [(K - 1) x C] (the bf16 inputs of the convolution, oldest first, zeros at the
// start) and ssm [nv x dk x dv] (fp32 recurrent state, zeros at the start).
FM_API int fm_q4_gdn(void* p, int layer, const float* X, int T, float* conv, float* ssm, float* Y) {
    Q4Model& m = Q4(p); const fm_q4_config& c = m.c;
    if (layer < 0 || layer >= c.n_layers || m.L[layer].attn) { set_err("not a linear_attention layer"); return -1; }
    if (c.lin_dv > 256 || c.lin_dk > 256) { set_err("head dimension > 256"); return -1; }
    const Q4Layer& Ly = m.L[layer]; const int H = c.hidden, nv = c.lin_nv, vd = c.lin_dv, VD = nv * vd, C = 2 * c.lin_nk * c.lin_dk + VD;
    fm_config f{}; f.hidden = H; f.lin_nk = c.lin_nk; f.lin_nv = nv; f.lin_dk = c.lin_dk; f.lin_dv = vd; f.conv_k = c.conv_k; f.eps = c.eps;
    Layer L1; L1.conv_w = Ly.conv_w; L1.A_log = Ly.A_log; L1.dt_bias = Ly.dt_bias;
    std::vector<float> QKV((size_t)T * C), Z((size_t)T * VD), A((size_t)T * nv), B((size_t)T * nv), core((size_t)T * VD);
    { LinJob j[2] = { { Ly.qkv, X, H, QKV.data(), C }, { Ly.z, X, H, Z.data(), VD } }; run_linears(m, j, 2, T); }
    q4_dense(m, Ly.in_b.data(), nv, H, X, H, T, B.data(), nv); q4_dense(m, Ly.in_a.data(), nv, H, X, H, T, A.data(), nv);
    std::vector<float> act((size_t)C), g(nv), beta(nv);
    for (int t = 0; t < T; t++) {
        const float* x = QKV.data() + (size_t)t * C;
        gdn_conv_act(L1, f, conv, x, act.data()); gdn_conv_push(f, conv, x);
        gdn_gates(L1, f, A.data() + (size_t)t * nv, B.data() + (size_t)t * nv, g.data(), beta.data());
        float* co = core.data() + (size_t)t * VD;
        m.pool->run(nv, [&](int h, int) {
            float o[256], tmp[256];
            gdn_head(f, ssm, act.data(), g.data(), beta.data(), h, o);
            for (int j = 0; j < vd; j++) tmp[j] = bf16r(o[j]);
            const float r = 1.0f / sqrtf(sumsq32(tmp, vd) / (float)vd + c.eps);
            const float* zz = Z.data() + (size_t)t * VD + (size_t)h * vd;
            for (int j = 0; j < vd; j++) {
                const float wh = bf16r(Ly.gnorm_w[j] * bf16r(tmp[j] * r));
                co[(size_t)h * vd + j] = bf16r(wh * (c.gate_sigmoid ? sigmoidf_(zz[j]) : siluf_(zz[j])));
            }
        });
    }
    LinJob jo{ Ly.out, core.data(), VD, Y, H }; run_linears(m, &jo, 1, T);
    return 0;
}

// expert selections counted by fm_q4_moe since the load or the last reset: out [n_layers x n_exp]
FM_API int fm_q4_expert_counts(void* p, int64_t* out, int reset) {
    Q4Model& m = Q4(p);
    for (int i = 0; i < m.c.n_layers; i++) for (int e = 0; e < m.c.n_exp; e++) { if (out) out[(size_t)i * m.c.n_exp + e] = (int64_t)m.L[i].cnt[e]; if (reset) m.L[i].cnt[e] = 0; }
    return m.c.n_layers * m.c.n_exp;
}

// out: matrices, index entries built now, index entries loaded, index bytes, index build seconds, E8 weights, package bytes of the matrices
FM_API int fm_q4_info(void* p, double* out, int n) {
    Q4Model& m = Q4(p); double w = 0, b = 0;
    for (auto& M : m.mats) { w += (double)M->m * M->n; b += (double)M->file.size; }
    const double v[7] = { (double)m.mats.size(), (double)m.index_built, (double)m.index_loaded, (double)m.index_bytes, m.index_build_s, w, b };
    for (int i = 0; i < n && i < 7; i++) out[i] = v[i];
    return 7;
}
