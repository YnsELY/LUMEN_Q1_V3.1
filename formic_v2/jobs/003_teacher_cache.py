# Formic V2 — caches du professeur sur P-Q (dev, conf), plancher numérique, courbes E8 au plus proche, statistiques de la table PLE,
# appels d'outil de référence du BF16 (dérivé de formic_inkling/jobs/003_protocol_teacher.py et 003c_teacher_cache.py)
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_agent, q4_toolcalls as TC
for m in (E, Q, q4_agent, TC): importlib.reload(m)
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; D = "/workspace/work_v2/data"
E.init(model, tok); Q.init(model); lm = model.model.language_model
print("fenêtres dev", E.load_protocol("dev"), "conf", E.load_protocol("conf"))
# lignes de la table PLE lues par chaque partie (pour les études de sensibilité)
pe = lm.layers[1].ple.ple_embedding; rows = []
h = pe.ngram_embedding.register_forward_pre_hook(lambda m, a: rows.append(a[0].reshape(-1).cpu()))
torch.cuda.reset_peak_memory_stats(); out = {}
for part in ("dev", "conf"):
    rows.clear(); t = time.time(); print(part, E.teacher_cache(part, force=True))
    u = torch.unique(torch.cat(rows)); torch.save(u, f"{D}/ple_rows_{part}.pt")
    out[part] = dict(seconds=time.time() - t, ple_rows_read=int(sum(r.numel() for r in rows)), ple_rows_unique=int(u.numel()))
h.remove(); out["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
print("caches du professeur :", out)
# plancher numérique : le professeur réévalué contre son propre cache (même graphe, mêmes lots)
t = time.time(); r, per = E.report("professeur_contre_lui_meme", "dev", save=False)
out["floor_same_graph"] = dict(kl_token=r["kl_token"], kl_macro=r["kl_macro"], agree=r["agree_token"], seconds=time.time() - t)
# plancher entre exécutions équivalentes : fenêtres brutes de 2048 évaluées une par une au lieu de par 8
W = E.S["pq"]["dev"]; T = E.S["teach"]["dev"]; kk = []
for i, w in enumerate(W):
    if w["kind"] == "raw" and len(w["ids"]) == 2048 and len(kk) < 16:
        hh = E._final_states(W, [i])[0]; kw, aw = E._kl_rows(hh, T[i].cuda(), model.lm_head.weight); kk.append(float(kw.mean()))
out["floor_batch1_vs_batch8"] = dict(kl_mean=sum(kk) / len(kk), kl_max=max(kk), windows=len(kk))
print("plancher numérique :", out["floor_same_graph"], out["floor_batch1_vs_batch8"])
# courbes E8 au plus proche par famille
c = Q.rtn_curves(force=True)
# statistiques de la table PLE (RMS par ligne), par têtes de n-grammes
Wt = pe.ngram_embedding.weight; n = Wt.shape[0]; off = pe.ngram_heads_offsets.tolist() + [sum(pe.head_vocab_sizes)]
hist = torch.zeros(64, dtype=torch.float64); s2 = 0.0; zeros = 0; per_head = [[0.0, 0] for _ in range(16)]; t = time.time(); mx = 0.0
for b in range(0, n, 4_000_000):
    x = Wt[b:b + 4_000_000].cuda().float(); rms = x.pow(2).mean(1).sqrt(); s2 += float(x.pow(2).sum().double()); zeros += int((rms == 0).sum()); mx = max(mx, float(x.abs().max()))
    lg = torch.log2(rms.clamp_min(2.0 ** -20)); hist += torch.histc(lg, bins=64, min=-20, max=-4).cpu().double()
    for hd in range(16):
        a, e = max(off[hd], b), min(off[hd + 1], b + 4_000_000)
        if e > a: per_head[hd][0] += float(rms[a - b:e - b].double().pow(2).sum()); per_head[hd][1] += e - a
    del x
out["ple_table"] = dict(rows=n, dims=128, padded_rows=n - off[-1], global_rms=(s2 / (n * 128)) ** 0.5, zero_rows=zeros, max_abs=mx, log2_rms_hist=dict(min=-20, max=-4, bins=hist.tolist()),
                        rms_by_head=[(v[0] / max(v[1], 1)) ** 0.5 for v in per_head], head_sizes=pe.head_vocab_sizes, seconds=time.time() - t)
print("table PLE : RMS globale %.5f, lignes nulles %d, max |w| %.3f, RMS par tête %s" % (out["ple_table"]["global_rms"], zeros, mx, [round(v, 5) for v in out["ple_table"]["rms_by_head"]]))
q = (hist.cumsum(0) / hist.sum()).tolist(); print("quantiles de log2(RMS de ligne) : 1%%=%.2f 10%%=%.2f 50%%=%.2f 90%%=%.2f 99%%=%.2f" % tuple(-20 + 0.25 * next(i for i, v in enumerate(q) if v >= p) for p in (0.01, 0.1, 0.5, 0.9, 0.99)))
json.dump(out, open(f"{RES}/teacher_cache.json", "w"), indent=1)
# appels d'outil de référence du BF16
tasks = [json.loads(l) for l in open(f"{D}/toolcall_tasks.jsonl")]
res = TC.run(model, tok, tasks, log=print); sc = TC.score(res, tasks)
json.dump(dict(score=sc, results=res), open(f"{RES}/toolcalls_BF16.json", "w"), ensure_ascii=False, indent=0)
print("appels d'outil du BF16 :", {k: v for k, v in sc.items() if k != "counts"})
