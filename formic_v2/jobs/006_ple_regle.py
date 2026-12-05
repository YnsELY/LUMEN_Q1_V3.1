# Formic V2 — table PLE : choix de la règle de pas à 4 bits (criblage sur un tiers de la sélection, cœur du professeur). Nouveau fichier.
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P
for m in (E, Q, P): importlib.reload(m)
E.init(model, tok); Q.init(model); lm = model.model.language_model
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
if "dev" not in E.S.get("pq", {}): E.load_protocol("dev"); E.teacher_cache("dev")
rows = E.lite_rows("dev", 3); out = dict(rows=len(rows), configs=[])
for mode, bits in (("ligne", 4.0), ("global", 4.0), ("ligne", 3.0), ("global", 3.0)):
    t = time.time(); val = P.solve(lm, mode, bits); tb = P.table_bits(lm, mode, val, stride=7)
    P.install(lm, mode, val)
    r, per = E.report(f"ple_{mode}_{bits:g}b_coeur_professeur", "dev", rows=rows, save=False)
    P.uninstall()
    out["configs"].append(dict(mode=mode, target_bpw=bits, val=val, table=tb, kl_macro=r["kl_macro"], kl_token=r["kl_token"], kl_agentic=r["by_domain"]["agentic"]["kl"],
                               by_domain={k: v["kl"] for k, v in r["by_domain"].items()}, agentic_by_segment={k: v["kl"] for k, v in r["agentic"]["by_segment"].items()}, seconds=time.time() - t))
    print("PLE %s %.1f bits : val=%.6g bpw=%.4f erreur relative=%.5f vecteurs nuls=%.3f -> KL agentique %.5f, globale %.5f (%.0fs)" % (
        mode, bits, val, tb["bpw"], tb["rel_mse"], tb["zero_vec_share"], r["by_domain"]["agentic"]["kl"], r["kl_macro"], time.time() - t))
    json.dump(out, open(f"{RES}/ple_regle_criblage.json", "w"), indent=1)
