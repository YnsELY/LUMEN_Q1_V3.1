# Formic V2 — taux d'acceptation du MTP avec le PROFESSEUR comme modèle principal : MTP BF16, puis MTP quantifié à ~4, ~3 et ~2,5 bpw
# (mandat § 7.3). 40 invites (16 appels d'outil, 12 conversations, 12 raisonnements), 96 jetons gloutons, generate(use_mtp=True) natif.
import sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_mtp as M, q4_quant as Q, q4_ple as P
importlib.reload(M); Q.init(model); Q.restore_teacher(); P.uninstall()
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; pr = M.make_prompts(tok); mu4 = json.load(open(RES + "/fixed_blocks.json"))["mtp"]["multiplier"]
out = dict(prompts=len(pr), professeur_mtp_bf16=M.measure(model, tok, pr, quant_mtp=False))
for tag, mu in (("4bpw", mu4), ("3bpw", 2 * mu4), ("2p5bpw", 2.83 * mu4)):
    out["professeur_mtp_" + tag] = M.measure(model, tok, pr, quant_mtp=True, mu=mu)
    json.dump(out, open(RES + "/mtp_acceptance_professeur.json", "w"), indent=1)
