VID = 'R6p3b'
# Formic V2 — taux d'acceptation du MTP quantifié (4 bpw) avec l'élève laissé en place par le job de grille qui précède (VID).
# Nouveau fichier. À placer dans la file juste après le job de grille : celui-ci laisse l'élève et sa table PLE quantifiée dans le
# modèle (le professeur n'est restauré qu'au début du job suivant). Fusionne le résultat dans results/mtp_acceptance.json.
import os, sys, json, glob, importlib
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_mtp as M, q4_campaign as C
importlib.reload(M)
RES = C.RES
last = max(glob.glob(RES + "/variant_*.json"), key=os.path.getmtime)
assert os.path.basename(last) == f"variant_{VID}.json", (last, VID)      # garde-fou : l'élève en place est bien celui de VID
pr = M.make_prompts(tok); r = M.measure(model, tok, pr, quant_mtp=True)
acc = json.load(open(RES + "/mtp_acceptance.json")); acc[VID] = r
json.dump(acc, open(RES + "/mtp_acceptance.json", "w"), indent=1)
print(f"[{VID}] acceptation du MTP à 4 bpw avec l'élève : {100 * r['acceptance']:.1f} % ; {r['tokens_per_pass']:.3f} jetons par passe")
