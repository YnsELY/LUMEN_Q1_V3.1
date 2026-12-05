"""Formic V2 (Qwen4): the GEMV kernels of the CUDA backend on the Qwen4 package, before any Qwen4 GPU graph exists (criterion family
"Q-C"). The matrices are placed in VRAM by the generic placement of the core (FV2 views of formic/q4/prepare.py; F1X4 on request) and
every E8 linear of the native blocks then runs on the GPU through run_linears (the "linears on the GPU" path of R0 v2: one launch,
one synchronisation and one download per product).

  FORMIC_NATIVE_LIB=<lib> python -B tools/q4_test_gpu.py --pkg <coeur> --ple <table_ple_4bits> --config <config.json> --cache <dir> --ref-dir <refs> [--f1x4 all] [--new 24]

Q-C1  GPU product == CPU product, bit for bit, on matrices of every family (T = 1 and T = 8).
Q-C2  kernel time of one product per family (fm_gpu_bench_matrix) and the sum over the products of one decoded token.
Q-C3  greedy generation with GPU linears: tokens vs PyTorch, tokens/s of this intermediate path (not the speed of a GPU graph).
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.q4.native import Q4Model, Q4Engine
from formic.q4.ple_table import PleTable
from formic.ink.pkg import bf16_round

FAM = {"experts gate_up (8 par couche)": ("layers.5.mlp.experts.gate_up_proj.17", 8 * 40), "experts down (8 par couche)": ("layers.5.mlp.experts.down_proj.17", 8 * 40),
       "expert partagé gate / up": ("layers.5.mlp.shared_expert.gate_proj", 2 * 40), "expert partagé down": ("layers.5.mlp.shared_expert.down_proj", 40),
       "DeltaNet in_proj_qkv": ("layers.5.linear_attn.in_proj_qkv", 30), "DeltaNet in_proj_z": ("layers.5.linear_attn.in_proj_z", 30), "DeltaNet out_proj": ("layers.5.linear_attn.out_proj", 30),
       "QSA q_proj": ("layers.3.self_attn.q_proj", 10), "QSA k_proj / v_proj": ("layers.3.self_attn.k_proj", 20), "QSA o_proj": ("layers.3.self_attn.o_proj", 10),
       "connexion hyper down": ("layers.5.attn_hyper_connection.input_mix_weight_down", 81), "connexion hyper up": ("layers.5.attn_hyper_connection.input_mix_weight_up", 81),
       "tête lm_head": ("lm_head", 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--ple", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--ref-dir", required=True); ap.add_argument("--f1x4", default=""); ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--budget-gb", type=float, default=60.0); ap.add_argument("--out", default=None)
    ap.add_argument("--fk", action="store_true", help="attach the FV2-K resume index <cache>/fk1 (formic.q4.prepare.prepare_fk)")
    a = ap.parse_args(); res = dict(f1x4=a.f1x4); rng = np.random.default_rng(3)
    m = Q4Model(a.pkg, a.cache, a.config); nfv = m.fv_attach(os.path.join(a.cache, "fv1")); res["fv_attachees"] = int(nfv)
    if a.fk and os.path.isdir(os.path.join(a.cache, "fk1")): res["fk_attachees"] = int(m.fk_attach(os.path.join(a.cache, "fk1")))
    X = {}; cpu = {}
    for lab, (name, _) in FAM.items():
        n = m.matrix_info(m.matrix_id(name))["n"]; X[name] = bf16_round(rng.standard_normal((8, n)).astype(np.float32)); cpu[name] = (m.gemv(name, X[name][:1]), m.gemv(name, X[name]))
    t0 = time.time(); res["gpu"] = m.gpu_init(); m.gpu_set_f1x4(a.f1x4); m.gpu_setup("gpu", a.budget_gb * 1e9); res["placement_s"] = round(time.time() - t0, 1)
    info = m.gpu_info(); res["gpu_info"] = {k: info[k] for k in ("mode", "resident_bytes", "matrices", "resident_fraction", "f1x4_matrices", "f1x4_bytes", "total", "free", "sms")}
    print("placement :", res["gpu"], res["gpu_info"], f"{res['placement_s']} s", flush=True)
    c1 = {}; c2 = {}; tot_ms = 0.0
    for lab, (name, per_tok) in FAM.items():
        i = m.matrix_id(name); y1 = m.gemv(name, X[name][:1]); y8 = m.gemv(name, X[name])
        c1[lab] = bool(np.array_equal(y1, cpu[name][0]) and np.array_equal(y8, cpu[name][1]))
        b = m.gpu_bench_matrix(i, T=1, reps=20); c2[lab] = dict(ms=round(b["ms"], 4), poids=int(b["weights"]), octets=int(b["bytes"]), par_jeton=per_tok, ms_par_jeton=round(b["ms"] * per_tok, 3))
        tot_ms += b["ms"] * per_tok
        print(f"  {lab} : GPU = CPU {c1[lab]} ; noyau {b['ms']:.4f} ms ; x{per_tok} par jeton = {b['ms'] * per_tok:.2f} ms", flush=True)
    res["C1"] = c1; res["C1_pass"] = all(c1.values()); res["C2"] = c2; res["C2_ms_noyaux_par_jeton"] = round(tot_ms, 2); res["C2_jetons_s_borne_noyaux"] = round(1000.0 / tot_ms, 1)
    print(f"Q-C1 {'PASS' if res['C1_pass'] else 'FAIL'} ; Q-C2 somme des noyaux GEMV d'un jeton : {tot_ms:.2f} ms (soit {1000.0 / tot_ms:.0f} jetons/s si rien d'autre ne coûtait)", flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    if a.new:
        E = Q4Engine(m); T = PleTable(a.ple, cache_path=os.path.join(a.cache, "ple_codes_i8.bin")).open(); D = np.load(os.path.join(a.ref_dir, "code96.npz"))
        prompt = [int(x) for x in D["tokens|i32"]]; ref = [int(x) for x in D["decode.tokens|i32"]]
        t0 = time.time(); sess = E.start(); lg = E.step(sess, prompt, T); t_pre = time.time() - t0; out = []; t1 = time.time()
        for _ in range(a.new):
            t = int(np.argmax(lg[-1])); out.append(t); lg = E.step(sess, [t], T)
        t_dec = time.time() - t1; same = sum(int(x == y) for x, y in zip(out, ref))
        res["C3"] = dict(invite=len(prompt), generes=len(out), identiques_pytorch=same, prefill_s=round(t_pre, 1), prefill_jetons_s=round(len(prompt) / t_pre, 1), decodage_s=round(t_dec, 1),
                         jetons_s=round(len(out) / t_dec, 2), jetons=out, erreur_gpu=int(m.gpu_error()))
        print("Q-C3 génération, linéaires sur GPU :", {k: v for k, v in res["C3"].items() if k != "jetons"}, flush=True)
        if a.out: json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    m.close()


if __name__ == "__main__":
    main()
