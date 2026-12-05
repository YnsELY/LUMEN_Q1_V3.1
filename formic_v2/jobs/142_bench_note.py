# Formic V2 — notation des benchmarks publics (hors GPU) : BFCL v4 à un tour et EvalPlus. Usage : python -B 142_bench_note.py BF16 F14
# BFCL : vérificateur AST officiel (lab/bench_bfcl.py). EvalPlus : `evalplus.sanitize` puis `evalplus.evaluate`, lancés sous
# l'utilisateur « nobody » (le code écrit par les modèles est exécuté : aucun droit d'écriture hors de son dossier de travail).
import os, sys, json, math, random, subprocess, shutil, collections
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_model, bench_bfcl as BB, bench_evalplus as BE
OUT = "/workspace/work_v2/bench/out"; RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; RUN = "/workspace/work_v2/bench/evalplus_run"
DEPS = "/workspace/work_v2/bench/evalplus_deps"; PY = "/workspace/venv/bin/python"
tags = sys.argv[1:]; tok = q4_model.load_tokenizer(); out = dict(tags=tags, bfcl={}, evalplus={})


def wilson(k, n, z=1.96):
    if n == 0: return [0.0, 0.0]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def paired(a, b, n_boot=10000, seed=0):
    """a, b : listes de 0/1 sur les mêmes questions. Différence b − a, IC 95 % par bootstrap apparié, test exact de McNemar."""
    n = len(a); d = [y - x for x, y in zip(a, b)]; rng = random.Random(seed); bs = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n): s += d[rng.randrange(n)]
        bs.append(s / n)
    bs.sort(); n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1); n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0); m = n01 + n10
    pv = min(1.0, 2 * sum(math.comb(m, k) for k in range(0, min(n01, n10) + 1)) / 2 ** m) if m else 1.0
    return dict(n=n, diff=sum(d) / n, ci95=[bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)]], gagne=n01, perd=n10, mcnemar_p=pv)


# ------------------------------------------------------------------------------------------------ BFCL
per = {}
for t in tags:
    p = f"{OUT}/bfcl_{t}.jsonl"
    if not os.path.exists(p): continue
    r = BB.score(tok, p); per[t] = r; cats = {}
    for c in BB.CATS:
        v = [x["valid"] for x in r.values() if x["cat"] == c]
        if v: cats[c] = dict(n=len(v), ok=sum(v), acc=sum(v) / len(v))
    def mean(names): return sum(cats[c]["acc"] for c in names) / len(names)
    def wmean(names): return sum(cats[c]["ok"] for c in names) / sum(cats[c]["n"] for c in names)
    agg = {}
    try:
        simple = mean(["simple_python", "simple_java", "simple_javascript"])
        agg["non_live_ast"] = (simple + cats["multiple"]["acc"] + cats["parallel"]["acc"] + cats["parallel_multiple"]["acc"]) / 4
        agg["live_ast"] = wmean(["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"])
        agg["irrelevance"] = cats["irrelevance"]["acc"]; agg["live_irrelevance"] = cats["live_irrelevance"]["acc"]; agg["live_relevance"] = cats["live_relevance"]["acc"]
    except KeyError: pass
    allv = [x["valid"] for x in r.values()]; ast = [x["valid"] for x in r.values() if "relevance" not in x["cat"]]
    agg["toutes_questions"] = dict(n=len(allv), ok=sum(allv), acc=sum(allv) / len(allv), ci95=wilson(sum(allv), len(allv)))
    agg["questions_avec_appel_attendu"] = dict(n=len(ast), ok=sum(ast), acc=sum(ast) / len(ast), ci95=wilson(sum(ast), len(ast)))
    err = collections.Counter(x["error_type"] for x in r.values() if not x["valid"])
    out["bfcl"][t] = dict(categories=cats, agregats=agg, erreurs=dict(err.most_common(12)), sans_fin_de_tour=sum(x["truncated"] for x in r.values()))
    json.dump({k: dict(cat=x["cat"], valid=x["valid"], error_type=x["error_type"]) for k, x in r.items()}, open(f"{RES}/bench_bfcl_detail_{t}.json", "w"))
    print(f"[bfcl {t}] " + " ".join(f"{c}:{100 * v['acc']:.1f}" for c, v in cats.items()))
    print(f"[bfcl {t}] toutes : {100 * agg['toutes_questions']['acc']:.2f} % ({agg['toutes_questions']['ok']}/{agg['toutes_questions']['n']}) ; " + " ".join(f"{k}:{100 * v:.1f}" for k, v in agg.items() if isinstance(v, float)))
if len(tags) >= 2 and all(t in per for t in tags[:2]):
    a, b = tags[0], tags[1]; ids = sorted(set(per[a]) & set(per[b])); cmp = {}
    groups = {"toutes_questions": lambda c: True, "questions_avec_appel_attendu": lambda c: "relevance" not in c, "non_live": lambda c: not c.startswith("live"), "live": lambda c: c.startswith("live"),
              "irrelevance (les deux)": lambda c: "irrelevance" in c}
    for g, f in groups.items():
        k = [i for i in ids if f(per[a][i]["cat"])]; cmp[g] = paired([int(per[a][i]["valid"]) for i in k], [int(per[b][i]["valid"]) for i in k])
    for c in BB.CATS:
        k = [i for i in ids if per[a][i]["cat"] == c]
        if k: cmp[c] = paired([int(per[a][i]["valid"]) for i in k], [int(per[b][i]["valid"]) for i in k], n_boot=2000)
    out["bfcl"][f"{b}_moins_{a}"] = cmp
    for g in groups: print(f"[bfcl {b} − {a}] {g} : {100 * cmp[g]['diff']:+.2f} points [{100 * cmp[g]['ci95'][0]:+.2f} ; {100 * cmp[g]['ci95'][1]:+.2f}] ; gagne {cmp[g]['gagne']}, perd {cmp[g]['perd']} ; McNemar p={cmp[g]['mcnemar_p']:.3f}")

# ------------------------------------------------------------------------------------------------ EvalPlus
os.makedirs(RUN + "/.cache/evalplus", exist_ok=True)
for f in os.listdir("/root/.cache/evalplus"):
    if not os.path.exists(f"{RUN}/.cache/evalplus/{f}"): shutil.copy(f"/root/.cache/evalplus/{f}", f"{RUN}/.cache/evalplus/{f}")
subprocess.run(["chown", "-R", "65534:65534", RUN], check=True)
ENV = dict(HOME=RUN, PYTHONPATH=DEPS, PATH="/usr/bin:/bin", TMPDIR=RUN, PYTHONDONTWRITEBYTECODE="1")
def as_nobody(args): return subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", PY, "-B"] + args, env=ENV, cwd=RUN, capture_output=True, text=True)
eper = {}
for t in tags:
    p = f"{OUT}/evalplus_{t}.jsonl"
    if not os.path.exists(p): continue
    sol, st = BE.solutions(tok, p); out["evalplus"][t] = dict(generation=st); eper[t] = {}
    for ds in ("humaneval", "mbpp"):
        f = f"{RUN}/{ds}_{t}.jsonl"
        for g in (f, f.replace(".jsonl", "-sanitized.jsonl"), f.replace(".jsonl", "-sanitized_eval_results.json"), f.replace(".jsonl", "-sanitized.eval_results.json")):
            if os.path.exists(g): os.remove(g)
        with open(f, "w") as h:
            for s in sol[ds]: h.write(json.dumps(s) + "\n")
        os.chown(f, 65534, 65534)
        r1 = as_nobody(["-m", "evalplus.sanitize", "--samples", f])
        fs = f.replace(".jsonl", "-sanitized.jsonl")
        if not os.path.exists(fs): print(r1.stdout[-800:], r1.stderr[-1500:]); raise SystemExit("sanitize a échoué")
        r2 = as_nobody(["-m", "evalplus.evaluate", "--dataset", ds, "--samples", fs, "--parallel", "48", "--i_just_wanna_run"])
        cand = [g for g in os.listdir(RUN) if g.startswith(f"{ds}_{t}-sanitized") and g.endswith("eval_results.json")]
        if not cand: print(r2.stdout[-1500:], r2.stderr[-2500:]); raise SystemExit("evaluate a échoué")
        ev = json.load(open(f"{RUN}/{cand[0]}"))["eval"]; base = {}; plus = {}
        for tid, v in ev.items(): base[tid] = int(v[0]["base_status"] == "pass"); plus[tid] = int(v[0]["base_status"] == "pass" and v[0]["plus_status"] == "pass")
        nb = len(base); eper[t][ds] = dict(base=base, plus=plus)
        out["evalplus"][t][ds] = dict(n=nb, base=sum(base.values()) / nb, plus=sum(plus.values()) / nb, base_ok=sum(base.values()), plus_ok=sum(plus.values()), plus_ci95=wilson(sum(plus.values()), nb))
        print(f"[evalplus {t}] {ds} : base {100 * sum(base.values()) / nb:.1f} % ; plus {100 * sum(plus.values()) / nb:.1f} % ({nb} problèmes)")
if len(tags) >= 2 and all(t in eper for t in tags[:2]):
    a, b = tags[0], tags[1]; cmp = {}
    for ds in ("humaneval", "mbpp", "les_deux"):
        for kind in ("base", "plus"):
            dss = ("humaneval", "mbpp") if ds == "les_deux" else (ds,)
            ids = [(d, i) for d in dss for i in sorted(set(eper[a][d][kind]) & set(eper[b][d][kind]))]
            cmp[f"{ds}_{kind}"] = paired([eper[a][d][kind][i] for d, i in ids], [eper[b][d][kind][i] for d, i in ids])
            c = cmp[f"{ds}_{kind}"]; print(f"[evalplus {b} − {a}] {ds} {kind} : {100 * c['diff']:+.2f} points [{100 * c['ci95'][0]:+.2f} ; {100 * c['ci95'][1]:+.2f}] ; gagne {c['gagne']}, perd {c['perd']} ; McNemar p={c['mcnemar_p']:.3f}")
    out["evalplus"][f"{b}_moins_{a}"] = cmp
json.dump(out, open(f"{RES}/bench_publics.json", "w"), indent=1, ensure_ascii=False)
