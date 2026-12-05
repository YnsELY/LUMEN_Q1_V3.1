# Formic V2 — diagnostic : pourquoi la KL des segments LUS (réponses d'outil, déclarations, système, utilisateur) est-elle élevée
# et presque indépendante de la taille de la perturbation ? (constat du job 006, 04/12 21:09 UTC). Nouveau fichier.
# Mesures, toutes sur le cœur du PROFESSEUR, un tiers de la sélection :
#  (a) bruit numérique pur : même fenêtre évaluée en double dans un lot de 2 (poids identiques) ;
#  (b) table PLE en mode global à 6 et 8 bits, puis perturbation multiplicative aléatoire de 1e-3 et 1e-4 (sans quantification) ;
#  (c) perturbation d'entrée seule : `embed` en E8 au plus proche à ~6 bits ; perturbation de sortie seule : tête à ~6 bits ;
#  (d) entropie et probabilité maximale du professeur par segment.
import os, sys, json, time, importlib, torch, torch.nn.functional as F
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_model, formic_q as fq
for m in (E, Q, P): importlib.reload(m)
E.init(model, tok); Q.init(model); lm = model.model.language_model; RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
if "dev" not in E.S.get("pq", {}): E.load_protocol("dev"); E.teacher_cache("dev")
Q.restore_teacher(); P.uninstall()
W = E.S["pq"]["dev"]; T = E.S["teach"]["dev"]; rows = E.lite_rows("dev", 3); out = {}
def seg_summary(per):
    r = E.summarize(per, "x")
    return dict(kl_macro=r["kl_macro"], by_domain={k: v["kl"] for k, v in r["by_domain"].items()}, agentic_by_segment={k: dict(kl=v["kl"], n=v["positions"]) for k, v in r["agentic"]["by_segment"].items()},
                written=r["agentic"]["written"]["kl"], read=r["agentic"]["read"]["kl"])
def show(tag, s): print("%-34s agentique %.5f | écrit %.5f | lu %.5f | " % (tag, s["by_domain"]["agentic"], s["written"], s["read"]) + " ".join("%s:%.4f" % (k[:9], v["kl"]) for k, v in s["agentic_by_segment"].items()) + " | code %.4f math %.4f" % (s["by_domain"].get("code", float("nan")), s["by_domain"].get("math", float("nan"))), flush=True)
# (a) bruit numérique : lot de 2 copies identiques
per = []
with torch.no_grad():
    for i in rows:
        w = W[i]
        if len(w["ids"]) > 9000: continue
        x = torch.tensor([w["ids"], w["ids"]], device="cuda"); h = lm(input_ids=x).last_hidden_state[0, w["score_from"]:len(w["ids"]) - 1]
        kw, aw = E._kl_rows(h, T[i].cuda(), model.lm_head.weight); s0 = w["score_from"]; n = len(w["ids"])
        per.append(dict(row=i, domain=w["domain"], subtype=w["subtype"], kind=w["kind"], n=int(kw.numel()), kl=float(kw.mean()), agree=float(aw.float().mean()), kl_vec=kw.float().cpu(), ag_vec=aw.cpu(),
                        lab=torch.tensor(w["lab"][s0 + 1:n]), written=torch.tensor(w["written"][s0 + 1:n], dtype=torch.bool)))
out["a_bruit_numerique_lot2"] = seg_summary(per); show("(a) bruit numérique (lot de 2)", out["a_bruit_numerique_lot2"])
rows_a = [p["row"] for p in per]
# (d) entropie du professeur par segment
ent = {}; 
with torch.no_grad():
    for i in rows_a:
        w = W[i]
        if w["domain"] != "agentic": continue
        ht = T[i].cuda(); s0 = w["score_from"]; n = len(w["ids"]); lab = torch.tensor(w["lab"][s0 + 1:n])
        for j in range(0, ht.shape[0], 768):
            lp = F.log_softmax(F.linear(ht[j:j + 768], E.S["T_head"]).float(), -1); p = lp.exp(); H = -(p * lp).sum(-1).cpu(); mp = p.max(-1).values.cpu(); l = lab[j:j + 768]
            for si, sn in enumerate(E.SEG):
                m = l == si
                if m.any(): d = ent.setdefault(sn, [0.0, 0.0, 0]); d[0] += float(H[m].sum()); d[1] += float(mp[m].sum()); d[2] += int(m.sum())
out["d_entropie_professeur"] = {k: dict(entropie=v[0] / v[2], proba_max=v[1] / v[2], n=v[2]) for k, v in ent.items()}
print("(d) entropie du professeur (nats) / proba max par segment :", {k: (round(v["entropie"], 3), round(v["proba_max"], 3)) for k, v in out["d_entropie_professeur"].items()})
def run(tag):
    per = E.evaluate("dev", rows_a); s = seg_summary(per); out[tag] = s; show(tag, s); json.dump(out, open(f"{RES}/diag_sensibilite_lue.json", "w"), indent=1)
# (b) table PLE
for bits in (6.0, 8.0):
    val = P.solve(lm, "global", bits); P.install(lm, "global", val); run(f"(b) PLE global {bits:g} bits"); P.uninstall()
for eps in (1e-3, 1e-4):
    g = torch.Generator(device="cuda").manual_seed(1)
    hk = P.emb(lm).register_forward_hook(lambda m, i, o, eps=eps: (o.cuda().float() * (1 + eps * torch.randn(o.shape, device="cuda", generator=g))).to(o.dtype))
    run(f"(b) PLE × (1 + {eps:g}·bruit)"); hk.remove()
# (c) entrée seule / sortie seule
for name, Wp in (("embed", lm.embed_tokens.weight), ("tete", model.lm_head.weight)):
    w0 = Wp.detach().clone(); r = fq.row_steps(Wp.float(), 0.0625); Qd, _ = fq.quantize_rtn(Wp.float(), r); Wp.copy_(Qd.to(Wp.dtype))
    rel = float(((Qd - w0.float()) ** 2).sum() / (w0.float() ** 2).sum()); del Qd
    run(f"(c) {name} seul, E8 au plus proche ~6 bits (err. rel. {rel:.1e})"); Wp.copy_(w0); del w0
json.dump(out, open(f"{RES}/diag_sensibilite_lue.json", "w"), indent=1)
