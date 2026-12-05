"""Formic V2 (Qwen4) oracle: QSA attention with its indexer on a window longer than `indexer_budget` (2 048 tokens), against the
PyTorch reference of the real package (file long2600.npz of formic_v2/jobs/150_references_moteur.py: input and output of the QSA
attention of layers 3 and 39 at every position, and the token indices selected by the indexer).

  python -B tools/q4_test_qsa_long.py --pkg <coeur dir> --config <config.json> --ref <long2600.npz> [--out f.json]

Reported per layer: share of queries whose set of visible keys is identical to the reference selection, number of differing
keys, relative error of the attention output on all positions and on the positions beyond the budget.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.q4.pkg import Q4Package
from formic.q4.ref import Q4Ref


def bf(a): return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


def rel(y, ref):
    return float(np.linalg.norm((y - ref).astype(np.float64)) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-30))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--config", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--layers", default="3,39"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); R = Q4Ref(Q4Package(a.pkg, config=a.config)); D = np.load(a.ref); res = {}
    budget = R.c["raw"]["indexer_budget"]
    for i in [int(x) for x in a.layers.split(",")]:
        t0 = time.time(); x = bf(D[f"layers.{i}.self_attn|in|bf16"]); ref = bf(D[f"layers.{i}.self_attn|out0|bf16"]); n = x.shape[0]
        sel = np.asarray(D[f"layers.{i}.self_attn.indexer|out|i64"]).reshape(n, -1)                 # physical key indices, -1 = none
        vis_ref = np.zeros((n, n), bool); rows = np.repeat(np.arange(n), sel.shape[1]); cols = sel.reshape(-1); ok = cols >= 0
        vis_ref[rows[ok], cols[ok]] = True
        ik = R.indexer_keys(i, x); vis = R.indexer_visible(i, x, ik, 0)
        same_rows = (vis == vis_ref).all(1); diff = int((vis != vis_ref).sum())
        y, _ = R.attention(i, x)
        e = dict(tokens=n, requetes_selection_identique=float(same_rows.mean()), requetes_au_dela_du_budget=int((np.arange(n) >= budget + 3).sum()),
                 selection_identique_au_dela=float(same_rows[budget:].mean()), cles_differentes=diff, cles_visibles_ref=int(vis_ref.sum()),
                 sortie_rel=rel(y, ref), sortie_rel_au_dela=rel(y[budget:], ref[budget:]), sortie_rel_avant=rel(y[:budget], ref[:budget]), s=round(time.time() - t0, 1))
        res[f"layer{i}"] = e; print(f"couche {i} :", e, flush=True); R.drop(f"layers.{i}.")
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
