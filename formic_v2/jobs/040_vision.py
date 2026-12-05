# Formic V2 — contrôle Vision : le BF16 lit-il des images simples, et que coûte la tour Vision quantifiée à 5 bpw (texte du professeur) ?
import sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_vision as V, q4_quant as Q, q4_ple as P
importlib.reload(V); Q.init(model); Q.restore_teacher(); P.uninstall(); V.set_vision(model, False)
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
items = V.build(tok); print("invites image :", [(it["tag"], len(it["ids"]), it["grid"]) for it in items])
ans = V.teacher(model, tok)
out = dict(answers=ans, teacher_self=V.evaluate(model))
n = V.set_vision(model, True); out["vision_5bpw_texte_professeur"] = V.evaluate(model); V.set_vision(model, False)
print("professeur contre lui-même :", out["teacher_self"]["kl"], "; tour Vision à 5 bpw (", n, "tenseurs), texte du professeur : KL %.5f, top-1 %.2f %%" % (out["vision_5bpw_texte_professeur"]["kl"], 100 * out["vision_5bpw_texte_professeur"]["agree"]), out["vision_5bpw_texte_professeur"]["by_prompt"])
json.dump(out, open(RES + "/vision_check.json", "w"), indent=1, ensure_ascii=False)
