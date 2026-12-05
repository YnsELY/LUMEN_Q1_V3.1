"""Formic V2 (Qwen4) oracle against the PyTorch reference outputs of the real package (criterion family "Q-I", to be registered in
docs/CRITERES_QWEN4.md before any engine measurement).

  python -B tools/q4_test_oracle.py --pkg <coeur dir> --config <config.json> --ref <prose96.npz> [--n 24] [--layers 0,1,3,38,39] [--out f.json]

The reference file is written by LUMEN_Q1_V3.1/formic_v2/jobs/150_references_moteur.py (PyTorch graph of transformers 5.26.0,
package F14, bf16): input of every layer, outputs of the routers, and for the detail layers the input / output of every module.
For each requested layer the oracle is fed the REFERENCE input of that layer (positions 0..n-1, so errors do not chain through
the 40 layers) and its outputs are compared with the reference: relative error ||y - ref|| / ||ref||, share of bf16 values that
are identical, routed experts identical. The PyTorch graph is not bit-reproducible (GPU bf16 matmul order), so the criterion is a
relative error, not an identity.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from formic.q4.pkg import Q4Package
from formic.q4.ref import Q4Ref


def bf(a): return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


def cmp(y, ref):
    y = np.asarray(y, np.float32); ref = np.asarray(ref, np.float32).reshape(y.shape)
    d = float(np.linalg.norm((y - ref).astype(np.float64))); n = float(np.linalg.norm(ref.astype(np.float64)))
    return dict(rel=d / max(n, 1e-30), same=float((y == ref).mean()), max_abs=float(np.abs(y - ref).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True); ap.add_argument("--config", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--layers", default="0,1,3,38,39"); ap.add_argument("--out", default=None)
    ap.add_argument("--head", action="store_true", help="also decode lm_head and compare the logits (slow: 248 320 rows)")
    ap.add_argument("--engine", action="store_true", help="E8 linears computed by the native core (formic.q4.native.Q4Engine) instead of NumPy")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    if a.engine:
        from formic.q4.native import Q4Model, Q4Engine
        R = Q4Engine(Q4Model(a.pkg, a.cache or os.path.join(os.path.dirname(a.pkg), "cache_q4"), a.config))
    else: R = Q4Ref(Q4Package(a.pkg, config=a.config))
    D = np.load(a.ref); keys = set(D.files); n = a.n; res = {}; t0 = time.time()

    def get(k):
        for suf in ("|bf16", "|f32", "|i64"):
            if k + suf in keys:
                x = D[k + suf]; return bf(x) if suf == "|bf16" else x
        return None
    toks = D["tokens|i32"][:n]
    for i in [int(x) for x in a.layers.split(",") if x != ""]:
        t = time.time(); x = get(f"layers.{i}|in")[:n]; nxt = get(f"layers.{i + 1}|in") if i + 1 < R.c["n_layers"] else get(f"layers.{i}|out")
        emb = None; e = {}
        if (i + 1) in R.c["ple_layer_ids"]:
            rows = get(f"layers.{i}.ple.ple_embedding.ngram_embedding|out"); ids_ref = get(f"layers.{i}.ple.ple_embedding.ngram_embedding|in")
            if rows is not None:
                emb = rows[:n].reshape(n, -1); mine = R.ple_indices(toks)
                e["ple_indices_egaux"] = bool(np.array_equal(mine, np.asarray(ids_ref).reshape(-1, mine.shape[1])[:n]))
        taps = {}; y, _ = R.layer(i, x, pos0=0, state=None, ple_emb=emb, taps=taps)
        e["couche"] = cmp(y, nxt[:n])
        for name, key in (("attn_mixed", f"layers.{i}.attn_hyper_connection|out0"), ("attn_inj", f"layers.{i}.attn_hyper_connection|out2"),
                          ("block", f"layers.{i}.linear_attn|out"), ("block", f"layers.{i}.self_attn|out0"), ("mlp_mixed", f"layers.{i}.mlp_hyper_connection|out0"),
                          ("mlp", f"layers.{i}.mlp|out")):
            ref = get(key)
            if ref is not None: e[key.split(".", 2)[2]] = cmp(taps[name], ref[:n])
        # blocks alone, fed with their own reference input (detail layers only)
        xin = get(f"layers.{i}.linear_attn|in")
        if xin is not None: e["gdn_seul"] = cmp(R.delta_net(i, xin[:n])[0], get(f"layers.{i}.linear_attn|out")[:n])
        xin = get(f"layers.{i}.self_attn|in")
        if xin is not None: e["qsa_seul"] = cmp(R.attention(i, xin[:n])[0], get(f"layers.{i}.self_attn|out0")[:n])
        xin = get(f"layers.{i}.mlp|in")
        if xin is not None:
            ym, rt = R.moe(i, xin[:n]); e["moe_seul"] = cmp(ym, get(f"layers.{i}.mlp|out")[:n])
            e["moe_seul_experts_identiques"] = float((np.sort(rt["indices"], -1) == np.sort(np.asarray(get(f"layers.{i}.mlp.gate|out2"))[:n], -1)).all(-1).mean())
        xin = get(f"layers.{i}.ple|in")
        if xin is not None and emb is not None: e["ple_seul"] = cmp(R.ple(i, xin[:n], emb)[0], get(f"layers.{i}.ple|out")[:n])
        ri = get(f"layers.{i}.mlp.gate|out2")
        if ri is not None:
            mine = np.sort(taps["route"]["indices"], -1); theirs = np.sort(np.asarray(ri)[:n], -1)
            e["experts_identiques"] = float((mine == theirs).all(-1).mean())
            if taps["route"]["logits"] is not None: e["routeur_logits"] = cmp(taps["route"]["logits"], get(f"layers.{i}.mlp.gate|out0")[:n])
        e["s"] = round(time.time() - t, 1); res[f"layer{i}"] = e; R.drop(f"layers.{i}.")
        print(f"couche {i} ({R.c['layer_types'][i]}) : " + " ; ".join(f"{k} {v['rel']:.2e} ({100 * v['same']:.0f} % id.)" if isinstance(v, dict) else f"{k} {v}" for k, v in e.items()), flush=True)
    hin = get(f"layers.{R.c['n_layers'] - 1}|out")
    if hin is not None:
        h = R.gated_residual("hyper_connection_mixer", hin[:n], combine=False); ref = get("lm_head|in")
        if ref is not None: res["mixer_final"] = cmp(h, ref[:n]); print("mélangeur final :", res["mixer_final"], flush=True)
        if a.head:
            from formic.q4.ref import lin
            lg = lin(h, R.W("lm_head")); ids = D["logits.top64.ids|i32"][:n]; vals = D["logits.top64.values|f32"][:n]
            mine = np.take_along_axis(lg, ids.astype(np.int64), -1)
            res["logits_top64"] = dict(cmp(mine, vals), argmax_egal=float((lg.argmax(-1) == ids[:, 0]).mean())); print("logits :", res["logits_top64"], flush=True)
    res["meta"] = dict(n=n, ref=os.path.basename(a.ref), seconds=round(time.time() - t0, 1), lineaires="coeur natif (fm_matrix_gemv)" if a.engine else "NumPy")
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
