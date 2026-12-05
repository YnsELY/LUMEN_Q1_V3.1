"""Formic V2 — gel de la sélection (mandat § 2 et § 6.3), puis lecture UNIQUE de la confirmation. CPU seulement.
  python -B 062_gel.py gel            -> écrit results/selection.lock.json (finalistes, règle, résultats de sélection, empreintes des
                                         fichiers scellés) ; refuse si le verrou existe déjà
  python -B 062_gel.py lire VID...    -> après le gel : imprime la confirmation des finalistes et les compare (bootstrap apparié)"""
import os, sys, json, hashlib, glob, datetime
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; SEALED = "/workspace/work_v2/sealed"; LOCK = RES + "/selection.lock.json"
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
if sys.argv[1] == "gel":
    assert not os.path.exists(LOCK), "sélection déjà gelée"
    rec = json.load(open(RES + "/recette_R.json")); out = dict(gele_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        finalistes=["T0", "R11"], recette=rec, regle=json.load(open(RES + "/criteres.json"))["regle_de_decision"], selection={}, comparaisons={},
        declaration="Aucun résultat de confirmation (fichiers de /workspace/work_v2/sealed) n'a été lu, affiché ni utilisé avant l'écriture de ce verrou. "
                    "Les tailles de la grille (phase D) appliquent la même recette à d'autres budgets : elles ne sont pas des candidats à la sélection.")
    for v in ("T0", "R11"):
        d = json.load(open(f"{RES}/pq_dev_{v}.json"))
        out["selection"][v] = dict(kl_agentic=d["by_domain"]["agentic"]["kl"], ci_agentic=d["ci"]["agentic"]["ci95"], kl_macro=d["kl_macro"], ci_macro=d["ci"]["macro"]["ci95"],
                                   kl_written=d["agentic"]["written"]["kl"], kl_read=d["agentic"]["read"]["kl"], kl_token=d["kl_token"], core_bytes=json.load(open(f"{RES}/variant_{v}.json"))["info"]["core_bytes_real"])
    for f in sorted(glob.glob(RES + "/compare_R11_vs_*_dev.json")):
        c = json.load(open(f)); out["comparaisons"][os.path.basename(f)] = dict(agentic=c["agentic"], macro=c["macro"], agentic_written=c["agentic_written"], rule=c["rule"])
    out["fichiers_scelles"] = {os.path.basename(p): dict(bytes=os.path.getsize(p), sha256=sha(p)) for p in sorted(glob.glob(SEALED + "/*"))}
    json.dump(out, open(LOCK, "w"), indent=1, ensure_ascii=False); print("gel écrit :", LOCK, "; fichiers scellés :", len(out["fichiers_scelles"]))
else:
    assert os.path.exists(LOCK), "geler d'abord"
    import q4_eval as E
    vids = sys.argv[2:]; R = {}; P = {}
    for v in vids:
        R[v] = json.load(open(f"{SEALED}/pq_conf_{v}.json")); P[v] = E.load_per(f"{SEALED}/perwin_conf_{v}.pt")
        r = R[v]; a = r["agentic"]
        print("[%s] conf : KL agentique %.4f [%.4f ; %.4f] | écrits %.4f | lus %.4f | réponses d'outil %.4f | globale %.4f [%.4f ; %.4f] | par jeton %.4f | top-1 %.1f %%" % (
            v, r["by_domain"]["agentic"]["kl"], r["ci"]["agentic"]["ci95"][0], r["ci"]["agentic"]["ci95"][1], a["written"]["kl"], a["read"]["kl"], a["by_segment"]["tool_response"]["kl"],
            r["kl_macro"], r["ci"]["macro"]["ci95"][0], r["ci"]["macro"]["ci95"][1], r["kl_token"], 100 * r["agree_token"]))
        print("      domaines : " + " ".join("%s:%.4f" % (k[:6], x["kl"]) for k, x in r["by_domain"].items()))
    out = {}
    for v in vids[1:]:
        c = {}
        for what in ["agentic", "macro", "token", "agentic_written", "seg:tool_response"] + [d for d in E.DOMAINS if d != "agentic"]:
            c[what] = E.boot_ratio(P[v], P[vids[0]], what)
        out[f"{v}_vs_{vids[0]}"] = c
        print("[%s contre %s, conf] " % (v, vids[0]) + " | ".join("%s %+.1f %% [%+.1f ; %+.1f]" % (k, 100 * x["gain"], 100 * x["ci95"][0], 100 * x["ci95"][1]) for k, x in c.items() if k in ("agentic", "macro", "token", "agentic_written", "seg:tool_response")))
        print("      domaines : " + " ".join("%s %+.1f%%" % (k[:6], 100 * x["gain"]) for k, x in c.items() if k in E.DOMAINS))
    json.dump(dict(lu_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), resultats={v: {k: x for k, x in R[v].items() if k != "per_window"} for v in vids}, comparaisons=out),
              open(f"{RES}/confirmation_{'_'.join(vids)}.json", "w"), indent=1)
