"""Formic V2 (Qwen4) oracle, whole chain tokens -> logits, against the PyTorch reference of the real package (criterion family
"Q-R"; reference files of formic_v2/jobs/150_references_moteur.py). The n-gram rows of the PLE table are taken from the reference
file (the table lookup itself is checked by tools/q4_test_ple_table.py); everything else comes from the package.

  python -B tools/q4_test_e2e.py --pkg <coeur dir> --config <config.json> --ref <prose96.npz> [--n 24] [--out f.json]

Reported: argmax agreement with PyTorch on the n positions, KL(PyTorch || oracle) on the support of PyTorch's 64 best logits
(exact thanks to the stored log-partition), relative error of the state after each layer (errors chain here, unlike
q4_test_oracle.py). PyTorch itself is not self-consistent on this graph: its cached decoding and its block pass differ by up to
several logits (see `bloc_vs_cache_max_abs` in the reference manifest), so identity is not expected.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.q4.pkg import Q4Package
from formic.q4.ref import Q4Ref


def bf(a): return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--config", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--out", default=None)
    ap.add_argument("--engine", action="store_true", help="E8 linears computed by the native core"); ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    if a.engine:
        from formic.q4.native import Q4Model, Q4Engine
        R = Q4Engine(Q4Model(a.pkg, a.cache or os.path.join(os.path.dirname(a.pkg), "cache_q4"), a.config))
    else: R = Q4Ref(Q4Package(a.pkg, config=a.config))
    D = np.load(a.ref); n = a.n; t0 = time.time()
    toks = D["tokens|i32"][:n]; rows = bf(D["layers.1.ple.ple_embedding.ngram_embedding|out|bf16"])[:n].reshape(n, -1)
    per = {}

    def on_layer(i, hidden):
        k = f"layers.{i + 1}|in|bf16" if i + 1 < R.c["n_layers"] else f"layers.{i}|out|bf16"
        ref = bf(D[k])[:n]; per[i] = float(np.linalg.norm((hidden - ref).astype(np.float64)) / np.linalg.norm(ref.astype(np.float64)))
    h, lg, _ = R.forward(toks, rows, on_layer=on_layer)
    ids = D["logits.top64.ids|i32"][:n].astype(np.int64); vals = D["logits.top64.values|f32"][:n]; lse = D["logits.logsumexp|f32"][:n]
    lg64 = lg.astype(np.float64); my_lse = np.log(np.exp(lg64 - lg64.max(-1, keepdims=True)).sum(-1)) + lg64.max(-1)
    lp_ref = vals.astype(np.float64) - lse[:, None]; lp_my = np.take_along_axis(lg64, ids, -1) - my_lse[:, None]
    p = np.exp(lp_ref); kl = (p * (lp_ref - lp_my)).sum(-1); mass = p.sum(-1)
    res = dict(n=n, argmax_egal=float((lg.argmax(-1) == ids[:, 0]).mean()), kl_top64_moyenne=float(kl.mean()), kl_top64_max=float(kl.max()), masse_top64_min=float(mass.min()),
               rel_par_couche={str(k): v for k, v in per.items()}, rel_couche_0=per[0], rel_couche_39=per[R.c["n_layers"] - 1], seconds=round(time.time() - t0, 1),
               lineaires="coeur natif (fm_matrix_gemv)" if a.engine else "NumPy", jetons_oracle=[int(x) for x in lg.argmax(-1)], jetons_pytorch=[int(x) for x in ids[:, 0]])
    print({k: v for k, v in res.items() if k != "rel_par_couche"}); print("erreur relative après les couches 0, 9, 19, 29, 39 :", [round(per[i], 4) for i in (0, 9, 19, 29, 39)])
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
