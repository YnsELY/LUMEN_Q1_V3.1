# Formic V2 — diagnostic par famille de tenseurs (mandat § 4.4 et § 2 bis point 6), sur l'élève VID dont les poids sont en RAM (C.S["stu"]).
# Méthode de formic_inkling/jobs/014_diag_agentic.py, étendue : (A) on remet au professeur une famille à la fois dans l'élève ;
# (B) on ne quantifie qu'une famille à la fois dans le professeur (sensibilités isolées, base de l'allocation mesurée).
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_campaign as C, q4_model
VID = globals().get("DIAG_VID", "T0"); RES = C.RES; lm = model.model.language_model
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
W = E.S["pq"]["dev"]; seen = {}; rows = []
for i, w in enumerate(W):
    c = seen.get(w["domain"], 0); seen[w["domain"]] = c + 1
    if c % (2 if w["domain"] == "agentic" else 3) == 0: rows.append(i)
fam = lambda n: "tete" if n.startswith("lm_head") else q4_model.family(n)
def layer_of(n): return int(n.split(".layers.")[1].split(".")[0]) if ".layers." in n else -1
def ev(tag):
    r, per = E.report(f"{VID}_diag_{tag}", "dev", rows=rows, save=False)
    return dict(kl_macro=r["kl_macro"], kl_token=r["kl_token"], by_domain={k: v["kl"] for k, v in r["by_domain"].items()},
                agentic_by_segment={k: dict(kl=v["kl"], positions=v["positions"]) for k, v in r["agentic"]["by_segment"].items()},
                agentic_written=r["agentic"]["written"]["kl"], agentic_read=r["agentic"]["read"]["kl"], agentic_by_kind={k: v["kl"] for k, v in r["agentic"]["by_kind"].items()})
out = dict(vid=VID, rows=len(rows), A_restore_one={}, B_only_one={}, params={})
for n, p in model.named_parameters():
    if n in C.S["stu"]: out["params"][fam(n)] = out["params"].get(fam(n), 0) + p.numel()
# élève complet : s'assure que les poids de l'élève sont en place
C.put_student(model, lambda n: True); P.install(lm, *ple)
out["student"] = ev("eleve")
vmult = json.load(open(f"{RES}/variant_{VID}.json"))["spec"]["mult"]
FA = ["experts", "deltanet", "qsa", "partage", "tete"] + (["hc"] if vmult.get("hc") else [])
for f in FA:
    q4_model.restore(model, pred=lambda n, f=f: fam(n) == f and "ngram_embedding" not in n)
    out["A_restore_one"][f] = ev("A_" + f); C.put_student(model, lambda n, f=f: fam(n) == f)
    json.dump(out, open(f"{RES}/diag_{VID}.json", "w"), indent=1)
P.uninstall(); out["A_restore_one"]["ple_table"] = ev("A_ple_table"); P.install(lm, *ple)
# (B) professeur + une seule famille quantifiée
Q.restore_teacher(); P.uninstall()
for f in FA + ["embed"]:
    C.put_student(model, lambda n, f=f: fam(n) == f)
    out["B_only_one"][f] = ev("B_" + f); q4_model.restore(model, pred=lambda n, f=f: fam(n) == f and "ngram_embedding" not in n)
    json.dump(out, open(f"{RES}/diag_{VID}.json", "w"), indent=1)
P.install(lm, *ple); out["B_only_one"]["ple_table"] = ev("B_ple_table"); P.uninstall()
for a in (0, 10, 20, 30):
    C.put_student(model, lambda n, a=a: fam(n) == "experts" and a <= layer_of(n) < a + 10)
    out["B_only_one"][f"experts_{a}-{a + 9}"] = ev(f"B_experts_{a}-{a + 9}")
    q4_model.restore(model, pred=lambda n, a=a: fam(n) == "experts" and a <= layer_of(n) < a + 10)
    json.dump(out, open(f"{RES}/diag_{VID}.json", "w"), indent=1)
# (C) criblage au plus proche (sans rétroaction) de familles que l'élève garde en BF16 : indexeur QSA seul, connexions hyper seules
import formic_q as fq
def rtn_family(f, mu):
    saved = {}
    for n, p in model.named_parameters():
        if fam(n) == f and p.dim() == 2:
            saved[n] = p.detach().clone(); r = fq.row_steps(p.float(), mu); Qd, _ = fq.quantize_rtn(p.float(), r); p.copy_(Qd.to(p.dtype))
    return saved
out["C_rtn_screen"] = {}
for f, mu in (("indexeur", 0.47), ("indexeur", 0.24), ("hc", 0.47), ("hc", 0.24)):
    saved = rtn_family(f, mu); out["C_rtn_screen"][f"{f}@{mu}"] = ev(f"C_{f}_{mu}")
    for n, p in model.named_parameters():
        if n in saved: p.copy_(saved[n])
    del saved; json.dump(out, open(f"{RES}/diag_{VID}.json", "w"), indent=1)
for k, r in out["C_rtn_screen"].items(): print("  (C) %-14s au plus proche, seul : agentique %.5f, écrit %.5f, globale %.5f, long %.5f" % (k, r["by_domain"]["agentic"], r["agentic_written"], r["kl_macro"], r["by_domain"].get("long", float("nan"))))
# sensibilité par poids : KL isolée / nombre de poids (base de l'allocation mesurée)
s = out["student"]
print("\n=== %s : contribution par famille (KL agentique / globale) ===" % VID)
print("élève complet : agentique %.5f, écrit %.5f, lu %.5f, globale %.5f" % (s["by_domain"]["agentic"], s["agentic_written"], s["agentic_read"], s["kl_macro"]))
for f, r in out["A_restore_one"].items(): print("  (A) %-10s remis au professeur : agentique %.5f (%+.1f %%), écrit %.5f (%+.1f %%), globale %.5f (%+.1f %%), réponses d'outil %.5f" % (
    f, r["by_domain"]["agentic"], 100 * (r["by_domain"]["agentic"] / s["by_domain"]["agentic"] - 1), r["agentic_written"], 100 * (r["agentic_written"] / s["agentic_written"] - 1), r["kl_macro"], 100 * (r["kl_macro"] / s["kl_macro"] - 1), r["agentic_by_segment"]["tool_response"]["kl"]))
for f, r in out["B_only_one"].items(): print("  (B) %-14s seul quantifié : agentique %.5f, écrit %.5f, globale %.5f, réponses d'outil %.5f, code %.5f" % (f, r["by_domain"]["agentic"], r["agentic_written"], r["kl_macro"], r["agentic_by_segment"]["tool_response"]["kl"], r["by_domain"].get("code", float("nan"))))
print("somme des KL isolées (agentique) : %.5f contre élève %.5f" % (sum(r["by_domain"]["agentic"] for f, r in out["B_only_one"].items() if "_" not in f or f == "ple_table"), s["by_domain"]["agentic"]))
json.dump(out, open(f"{RES}/diag_{VID}.json", "w"), indent=1)
