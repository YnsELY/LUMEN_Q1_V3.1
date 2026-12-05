"""Formic V2 (Qwen4) in the native core, first checks (criterion family "Q-N"):
  N1  fm_q4_load opens the package (every matrix parsed, shapes checked, index of decoder states built or loaded);
  N2  rows decoded by the core == rows decoded by the unmodified V7 codec (bf16 bits and steps), on a sample of matrices;
  N3  fused decode + GEMV of the core == bf16(W x) computed from the decoded weights in float64 then rounded, on bf16 inputs.

  FORMIC_NATIVE_LIB=<lib> python -B tools/q4_test_native.py --pkg <coeur dir> --config <config.json> --cache <dir> [--out f.json]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.q4.native import Q4Model
from formic.ink.pkg import bf16_round


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--config", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=None); a = ap.parse_args(); res = {}; t0 = time.time()
    m = Q4Model(a.pkg, a.cache, a.config); res["N1"] = dict(m.q4_info(), load_s=round(time.time() - t0, 1)); print("N1", res["N1"], flush=True)
    names = ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.out_proj", "layers.3.self_attn.q_proj", "layers.3.self_attn.o_proj",
             "layers.0.attn_hyper_connection.input_mix_weight_down", "layers.0.attn_hyper_connection.input_mix_weight_up", "layers.17.mlp.shared_expert.gate_proj",
             "layers.0.mlp.experts.gate_up_proj.7", "layers.39.mlp.experts.down_proj.200", "hyper_connection_mixer.input_mix_weight_up"]
    rng = np.random.default_rng(0); n2 = {}; n3 = {}
    for name in names:
        i = m.matrix_id(name); inf = m.matrix_info(i); W = m.package.mat(name); U, st = m.package.codes(name)
        C, B, S = m.matrix_decode(i, 0, inf["m"])
        n2[name] = dict(codes=bool(np.array_equal(C, U)), poids_bf16=bool(np.array_equal((B.astype(np.uint32) << 16).view(np.float32), W)),
                        pas=bool(np.array_equal(S, np.asarray(st, np.float16).view(np.uint16))))
        X = bf16_round(rng.standard_normal((4, inf["n"])).astype(np.float32)); Y = m.gemv(name, X)
        ref = bf16_round((X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32))
        n3[name] = dict(identiques=float((Y == ref).mean()), rel=float(np.linalg.norm((Y - ref).astype(np.float64)) / np.linalg.norm(ref.astype(np.float64))))
        print(name, n2[name], n3[name], flush=True)
    res["N2"] = n2; res["N3"] = n3; res["N2_pass"] = all(all(v.values()) for v in n2.values()); res["seconds"] = round(time.time() - t0, 1)
    print("N2", "PASS" if res["N2_pass"] else "FAIL")
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    m.close()


if __name__ == "__main__":
    main()
