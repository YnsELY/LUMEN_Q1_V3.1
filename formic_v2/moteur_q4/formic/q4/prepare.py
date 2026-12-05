"""Cache of a Formic V2 (Qwen4) package: decoder-state index + FV2 fast views, every row verified bit for bit against the
canonical decoder (same files and report format as formic/prepare.py and formic/ink/prepare.py, so the generic GPU placement
reads them unchanged). The PLE table has its own fixed-width cache (formic/q4/ple_table.py).

  python -m formic.q4.prepare <coeur dir> <cache> --config <config.json> [--threads N] [--rebuild] [--ple <table_ple_4bits dir>]

lm_head has 248 320 rows (a multiple of 8): no padded copy is needed, unlike Inkling's unembed.
"""
import argparse, json, os, sys, time
from . import native as q4n
from .. import native as qn

FORMAT = "FV2"


def prepare(pkg, cache, config, threads=0, rebuild=False, log=print, limit=None):
    t0 = time.time()
    m = q4n.Q4Model(pkg, cache, config, threads=threads)
    inf = m.q4_info()
    log(f"index : {int(inf['matrices'])} matrices, {inf['index_bytes'] / 1e6:.1f} Mo ({int(inf['index_built'])} construites, {int(inf['index_loaded'])} chargées)")
    fvdir = os.path.join(cache, "fv1"); os.makedirs(fvdir, exist_ok=True)
    rep_path = os.path.join(fvdir, "fv1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    report.pop("_summary", None)
    names = [n for n in m.matrix_names() if n != "embed_tokens"]       # the embedding is read by rows (decoder index)
    if limit: names = names[:limit]
    tot_src = tot_fv = 0
    for k, name in enumerate(names):
        i = m.matrix_id(name); path = os.path.join(fvdir, name + ".fv1"); inf_m = m.matrix_info(i)
        r = report.get(name)
        if (r and r.get("format") == FORMAT and os.path.exists(path) and os.path.getsize(path) == r["fv_bytes"] and not rebuild):
            tot_src += inf_m["file_size"]; tot_fv += r["fv_bytes"]; continue
        nb = m.fv_build(i, path)
        report[name] = dict(format=FORMAT, src_bytes=inf_m["file_size"], fv_bytes=nb, verified=False)
        tot_src += inf_m["file_size"]; tot_fv += nb
        if (k + 1) % 1000 == 0 or k == len(names) - 1:
            json.dump(report, open(rep_path, "w"), indent=0); log(f"  {FORMAT} {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.fv_attach(fvdir)
    bad = []
    for k, name in enumerate(names):
        r = report[name]
        if r.get("verified"):
            continue
        nbad = m.fv_verify(m.matrix_id(name))
        r.update(mismatching_rows=int(nbad), verified=(nbad == 0))
        if nbad:
            bad.append(name)
        if (k + 1) % 2000 == 0:
            json.dump(report, open(rep_path, "w"), indent=0); log(f"  vérifié {k + 1}/{len(names)} ({time.time() - t0:.0f}s)")
    m.close()
    for name in bad:
        try:
            os.remove(os.path.join(fvdir, name + ".fv1"))
        except OSError:
            pass
    fam = {}
    for n in names:
        f = ("experts" if ".mlp.experts." in n else "partage" if "shared_expert" in n else "deltanet" if "linear_attn" in n else "qsa" if "self_attn" in n
             else "connexions_hyper" if "hyper_connection" in n else n)
        d = fam.setdefault(f, [0, 0, 0]); d[0] += 1; d[1] += report[n]["src_bytes"]; d[2] += report[n]["fv_bytes"]
    summary = dict(matrices=len(names), verified=sum(1 for n in names if report[n].get("verified")), failures=bad, src_bytes=tot_src,
                   fv_bytes=tot_fv, overhead_pct=100.0 * (tot_fv / max(tot_src, 1) - 1), seconds=round(time.time() - t0, 1),
                   par_famille={k: dict(matrices=v[0], src_bytes=v[1], fv_bytes=v[2]) for k, v in fam.items()}, runtime=qn.lib().fm_version().decode())
    report["_summary"] = summary
    json.dump(report, open(rep_path, "w"), indent=0)
    log(f"{FORMAT} : {summary['verified']}/{summary['matrices']} matrices vérifiées identiques, {tot_fv / 1e9:.3f} Go "
        f"(source {tot_src / 1e9:.3f} Go, {summary['overhead_pct']:+.2f} %), échecs : {bad or 'aucun'}")
    return summary


def prepare_fk(pkg, cache, config, threads=0, rebuild=False, min_cols=256, log=print, dense_only=False):
    """FV2-K resume index (exact decoder states at K-segment boundaries; FV2 payload unchanged): the GPU then splits each row in
    K segments computed in parallel and reduced in a fixed order. -> <cache>/fk1/<name>.fk1. Same policy as formic/ink/prepare.py.
    dense_only: skip the routed experts (20 480 small matrices, meant for F1X4 in VRAM)."""
    from ..prepare import seg_cols_for
    t0 = time.time(); m = q4n.Q4Model(pkg, cache, config, threads=threads); m.fv_attach(os.path.join(cache, "fv1"))
    fkdir = os.path.join(cache, "fk1"); os.makedirs(fkdir, exist_ok=True); rep_path = os.path.join(fkdir, "fk1_report.json")
    report = json.load(open(rep_path)) if (os.path.exists(rep_path) and not rebuild) else {}
    report.pop("_summary", None); tot = 0; hist = {}
    for name in m.matrix_names():
        ex = ".mlp.experts." in name
        if name == "embed_tokens" or (dense_only and ex): continue
        i = m.matrix_id(name); inf = m.matrix_info(i)
        sc = seg_cols_for(inf["m"], inf["n"], target_units=2048 if ex else 4096, min_cols=min_cols if ex else min_cols // 2)
        path = os.path.join(fkdir, name + ".fk1"); r = report.get(name)
        if r and r.get("seg_cols") == sc and (sc >= inf["n"] or os.path.exists(path)) and not rebuild:
            tot += r.get("bytes", 0); continue
        if sc >= inf["n"]:
            report[name] = dict(seg_cols=sc, nseg=1, bytes=0); continue
        nseg = m.fk_build(i, sc, path); b = os.path.getsize(path); tot += b
        report[name] = dict(seg_cols=sc, nseg=nseg, bytes=b); hist[nseg] = hist.get(nseg, 0) + 1
    report["_summary"] = dict(index_bytes=tot, min_cols=min_cols, seconds=round(time.time() - t0, 1), nseg_hist=hist, dense_only=dense_only)
    json.dump(report, open(rep_path, "w"), indent=0); m.close()
    log(f"FV2-K : index de reprise {tot / 1e6:.1f} Mo, segments {hist} ({time.time() - t0:.0f}s)")
    return report["_summary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pkg"); ap.add_argument("cache"); ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=0); ap.add_argument("--rebuild", action="store_true"); ap.add_argument("--ple", default=None)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()
    s = prepare(a.pkg, a.cache, a.config, a.threads, a.rebuild)
    if a.ple:
        from .ple_table import PleTable
        t = PleTable(a.ple, cache_path=os.path.join(a.cache, "ple_codes_i8.bin"))
        if not os.path.exists(t.cache_path + ".json"): s["ple"] = t.build_cache()
    if a.summary: json.dump(s, open(a.summary, "w"), indent=1)
    sys.exit(0 if not s["failures"] else 1)
