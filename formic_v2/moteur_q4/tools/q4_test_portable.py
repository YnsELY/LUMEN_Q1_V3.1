"""Formic V2 (Qwen4): the portable SIMD emulation of the core (FORMIC_SIMD_SCALAR, the reference of the ARM64 / Mac build,
addendum H1) against the AVX2 library, on the Qwen4 package (criterion "Q-H1": every array identical bit for bit).

  make  (AVX2 library):      FORMIC_NATIVE_LIB=<avx2 lib>   python -B tools/q4_test_portable.py make  --pkg .. --config .. --cache .. --ref prose96.npz --file q4_h1.npz
  check (scalar / ARM64):    FORMIC_NATIVE_LIB=<other lib>  python -B tools/q4_test_portable.py check --pkg .. --config .. --cache .. --ref prose96.npz --file q4_h1.npz

Workload: fused decode + GEMV of ten matrices of every family at T = 1 and T = 8, then two whole layers (one Gated DeltaNet, one QSA)
and the final mixer + lm_head on 16 reference positions, run by Q4Engine (E8 linears in the core). Only the core differs between the
two runs: the NumPy part of the graph is the same code on the same machine.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic import native as qn
from formic.q4.native import Q4Model, Q4Engine
from formic.ink.pkg import bf16_round

NAMES = ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z", "layers.0.linear_attn.out_proj", "layers.3.self_attn.q_proj", "layers.3.self_attn.o_proj",
         "layers.0.attn_hyper_connection.input_mix_weight_down", "layers.0.attn_hyper_connection.input_mix_weight_up", "layers.17.mlp.shared_expert.gate_proj",
         "layers.0.mlp.experts.gate_up_proj.7", "layers.39.mlp.experts.down_proj.200"]


def bf(a): return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("action", choices=["make", "check"]); ap.add_argument("--pkg", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--file", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(); m = Q4Model(a.pkg, a.cache, a.config); E = Q4Engine(m); rng = np.random.default_rng(1); arr = {}
    for name in NAMES:
        n = m.matrix_info(m.matrix_id(name))["n"]; X = bf16_round(rng.standard_normal((8, n)).astype(np.float32))
        arr["gemv1." + name] = m.gemv(name, X[:1]); arr["gemv8." + name] = m.gemv(name, X)
    D = np.load(a.ref); n = 16
    for i in (0, 3):
        y, _ = E.layer(i, bf(D[f"layers.{i}|in|bf16"])[:n]); arr[f"layer{i}"] = y
    h, lg = E.final(bf(D["layers.39|out|bf16"])[:4]); arr["final_h"] = h; arr["logits"] = lg
    simd = qn.simd_name()
    if a.action == "make":
        np.savez(a.file, **arr); json.dump(dict(simd=simd, arrays=sorted(arr)), open(a.file + ".json", "w")); print(f"{len(arr)} tableaux écrits (bibliothèque {simd})"); return
    ref = np.load(a.file); meta = json.load(open(a.file + ".json")); res = {}
    for k in sorted(arr):
        same = bool(np.array_equal(ref[k], arr[k])); res[k] = same
        if not same: print(k, "DIFFÉRENT, max |diff| =", float(np.abs(ref[k] - arr[k]).max()))
    ok = all(res.values()); print(f"bibliothèque de référence : {meta['simd']} ; cette bibliothèque : {simd} ; {sum(res.values())} / {len(res)} tableaux identiques ; {'PASS' if ok else 'FAIL'}")
    if a.out: json.dump(dict(reference=meta["simd"], cette_bibliotheque=simd, tableaux=res, identiques=sum(res.values()), total=len(res), passe=ok), open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
