# Formic V2 — R6p3b : même recette et même budget que R6p3 (6,3 Go), plan de budget recalé sur la passe R6p3.
# Raison : à 6,3 Go, les bits réels des experts dépassent l'estimation au plus proche (rapports étalonnés à 11 Go), et la tête, qui absorbe
# le reliquat, a été poussée à 1,32 bpw (multiplicateur 1,887 au lieu de m/4 = 0,535). R6p3b remet la tête à son débit nominal.
SIZE_GB = 6.3; VID = 'R6p3b'; FULL = False; RATIO_FROM = 'R6p3'
# Formic V2 — recette R (results/recette_R.json) à une taille de cœur donnée : passe, sélection, confirmation scellée, relecture du
# paquet, vérification d'appels d'outil. Pour la taille de référence (R11) : comparaison au témoin, courbe de la table PLE (2 à 8 bits,
# fichiers FE8 réels) et taux d'acceptation du MTP quantifié. Gabarit instancié par jobs/031_make_grid_jobs.py (SIZE_GB, VID).
import os, sys, json, time, importlib, shutil, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C, q4_mtp as M
for m in (E, Q, P, C, M): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; D = "/workspace/work_v2/data"; lm = model.model.language_model
Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
REC = json.load(open(RES + "/recette_R.json")); ref = json.load(open(RES + "/budget_reference.json"))
X = torch.load(f"{D}/{REC['cal']}.pt"); tokw = None
if REC.get("tokw"):
    L = torch.load(f"{D}/{REC['cal']}_lab.pt"); lab = L["lab"].long(); known = L["known"][:, None].expand_as(lab); tokw = torch.ones(lab.shape, dtype=torch.float32)
    for s_ in REC["tokw"]["segments"]: tokw[(lab == s_) & known] = REC["tokw"]["weight"]
core = ref["core_bytes_real"] if SIZE_GB is None else SIZE_GB * 1e9
RATIO = C.ratios_from_pass(RATIO_FROM)      # rapports bits LDLQ / bits estimés mesurés sur la première passe à cette taille
print("rapports mesurés sur la passe", RATIO_FROM, ":", {k: round(v, 4) for k, v in RATIO.items()}, "; référence :", {k: round(v, 4) for k, v in ref["ratios"].items()})
spec = C.make_spec(model, core, REC["rel"], ratio=RATIO, absorb=True, extra=REC.get("extra") or {})
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print(VID, ": cœur visé %.3f Go ; calibration %s %s ; multiplicateurs" % (core / 1e9, REC["cal"], tuple(X.shape)), {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()})
out, per = C.run_variant(VID, spec, X, model, tok, ple=ple, conf=True, toolcalls=True, tokw=tokw)
if FULL:
    for r_ in REC.get("compare_to", ["T0"]): C.compare(VID, r_)
    # --- taux d'acceptation du MTP quantifié avec l'élève (configuration de déploiement)
    pr = M.make_prompts(tok); acc = {}
    acc[VID] = M.measure(model, tok, pr, quant_mtp=True); acc["eleve"] = acc[VID]
    json.dump(acc, open(RES + "/mtp_acceptance.json", "w"), indent=1)
    # --- Vision : élève complet + tour Vision quantifiée à 5 bpw, sur les invites du job 040 (états du professeur en mémoire)
    try:
        import q4_vision as V
        if V.S.get("items") and "h" in V.S["items"][0]:
            vr = dict(eleve_texte_seul=V.evaluate(model)); V.set_vision(model, True); vr["eleve_et_vision_5bpw"] = V.evaluate(model); V.set_vision(model, False)
            json.dump(vr, open(RES + f"/vision_{VID}.json", "w"), indent=1)
            print("Vision : élève (tour BF16) KL %.4f ; élève + tour à 5 bpw KL %.4f, top-1 %.1f %%" % (vr["eleve_texte_seul"]["kl"], vr["eleve_et_vision_5bpw"]["kl"], 100 * vr["eleve_et_vision_5bpw"]["agree"]))
    except Exception as e:
        print("Vision non évaluée :", repr(e)[:200])
    # --- courbe de la table PLE, cœur de l'élève fixé
    cur = dict(vid=VID, points=[])
    for bits in (2.0, 3.0, 4.0, 6.0, 8.0):
        t = time.time(); val = P.solve(lm, "global", bits) if bits != 4.0 else ple[1]; tb = P.table_bits(lm, "global", val)
        P.install(lm, "global", val); r, pw = E.report(f"{VID}_ple{bits:g}", "dev", save=False)
        E.save_per(pw, f"/workspace/work_v2/perwin/dev_{VID}_ple{bits:g}.pt")
        nb = P.export(lm, "global", val, f"{Q.PKG_ROOT}/ple_{bits:g}b")
        man = json.load(open(f"{Q.PKG_ROOT}/ple_{bits:g}b/manifest.json")); json.dump(man, open(f"{RES}/manifests/manifest_ple_{bits:g}b.json", "w"))
        # relecture de 3 fragments : décodage FE8 = lignes quantifiées à la volée
        sys.path.insert(0, Q.CODEC); import package, numpy as np; bad = 0
        for s_ in (0, 63, 127):
            U, st, _ = package.read_tensor(f"{Q.PKG_ROOT}/ple_{bits:g}b", f"ple_table.shard_{s_}")
            dec = (torch.from_numpy(U).float() * (float(st[0]) / 2)).view(-1, 128).to(torch.bfloat16)
            x = P.emb(lm).weight[s_ * P.SHARD_ROWS:(s_ + 1) * P.SHARD_ROWS].cuda().float(); q = P.quant_rows(x, "global", val)[2].to(torch.bfloat16).cpu(); bad += int(not torch.equal(dec, q))
        shutil.rmtree(f"{Q.PKG_ROOT}/ple_{bits:g}b")
        cur["points"].append(dict(bits=bits, val=val, ideal_bpw=tb["bpw"], rel_mse=tb["rel_mse"], real_bytes=nb, real_bpw=8 * nb / (160003584 * 128), reread_mismatch=bad, kl_agentic=r["by_domain"]["agentic"]["kl"],
                                  kl_written=r["agentic"]["written"]["kl"], kl_read=r["agentic"]["read"]["kl"], kl_macro=r["kl_macro"], kl_token=r["kl_token"], by_domain={k: v["kl"] for k, v in r["by_domain"].items()},
                                  ci_agentic=r["ci"]["agentic"]["ci95"], ci_macro=r["ci"]["macro"]["ci95"], seconds=time.time() - t))
        print("PLE %g bits : %d octets réels (%.4f bpw), relecture %d différence(s) ; KL agentique %.4f, écrits %.4f, globale %.4f ; %.0fs" % (bits, nb, 8 * nb / (160003584 * 128), bad, r["by_domain"]["agentic"]["kl"], r["agentic"]["written"]["kl"], r["kl_macro"], time.time() - t))
        json.dump(cur, open(f"{RES}/ple_courbe.json", "w"), indent=1)
    P.uninstall(); r, pw = E.report(f"{VID}_pleBF16", "dev", save=False)
    cur["points"].append(dict(bits=16.0, val=None, ideal_bpw=16.0, real_bytes=2 * 160003584 * 128, kl_agentic=r["by_domain"]["agentic"]["kl"], kl_written=r["agentic"]["written"]["kl"], kl_read=r["agentic"]["read"]["kl"],
                              kl_macro=r["kl_macro"], kl_token=r["kl_token"], by_domain={k: v["kl"] for k, v in r["by_domain"].items()}))
    json.dump(cur, open(f"{RES}/ple_courbe.json", "w"), indent=1)
