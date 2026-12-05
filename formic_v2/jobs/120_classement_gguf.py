"""Formic V2 — classement du paquet final (cœur 14 Go) contre les GGUF concurrents, sur le MÊME corpus (protocole P-Q : 150 fenêtres de
sélection + 154 de confirmation = 304 fenêtres), le même professeur BF16 et le même graphe. CPU seulement.
  python -B 120_classement_gguf.py F14 <tag GGUF> [<tag GGUF> ...]
Écrit results/classement_gguf.json et docs_gabarits/classement_gguf_tables.md (tableaux en Markdown, nombres mesurés).
Définitions : KL globale = moyenne des KL des 8 domaines ; KL prose = moyenne des domaines « encyclopedic » (Wikipédia) et « long »
(documents longs), c'est-à-dire le texte suivi ; KL code et KL agentique = domaines du même nom ; IC 95 % par bootstrap des fenêtres
stratifié par domaine ; rapports au paquet Formic V2 par bootstrap apparié (mêmes fenêtres)."""
import os, sys, json, datetime
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; PW = "/workspace/work_v2/perwin"; SEALED = "/workspace/work_v2/sealed"
DOC = "/workspace/LUMEN_Q1_V3.1/formic_v2/docs_gabarits/classement_gguf_tables.md"
PROSE = ("encyclopedic", "long"); tags = sys.argv[1:]; ours = tags[0]
NOM = {"F14": "**Formic V2 (LUMEN), cœur 14 Go**", "unsloth_UD-IQ2_S": "Unsloth UD-IQ2_S", "unsloth_UD-IQ3_XXS": "Unsloth UD-IQ3_XXS", "bartowski_IQ2_S": "bartowski IQ2_S",
       "IsValorum_APEX-MiniPlus-V3": "IsValorum APEX MiniPlus V3"}


def load(tag):
    d = E.load_per(f"{PW}/dev_{tag}.pt"); c = E.load_per(f"{SEALED}/perwin_conf_{tag}.pt")
    for w in c: w["row"] += 100000
    return dict(dev=d, conf=c, tout=d + c)


def prose(per): return [w for w in per if w["domain"] in PROSE]


def stats(per):
    s = E.summarize(per, "x"); bd = {k: v["kl"] for k, v in s["by_domain"].items()}
    return dict(windows=len(per), positions=s["positions"], kl_global=s["kl_macro"], ci_global=E.boot_ci(per, "macro")["ci95"], kl_prose=sum(bd[d] for d in PROSE) / len(PROSE),
                ci_prose=E.boot_ci(prose(per), "macro")["ci95"], kl_code=bd["code"], ci_code=E.boot_ci(per, "code")["ci95"], kl_agentic=bd["agentic"], ci_agentic=E.boot_ci(per, "agentic")["ci95"],
                kl_written=s["agentic"]["written"]["kl"], kl_read=s["agentic"]["read"]["kl"], kl_token=s["kl_token"], top1=s["agree_token"], by_domain=bd,
                top1_by_domain={k: v["agree"] for k, v in s["by_domain"].items()})


def ratios(a, b):
    out = {}
    for k, what, f in (("global", "macro", None), ("prose", "macro", prose), ("code", "code", None), ("agentic", "agentic", None), ("written", "agentic_written", None)):
        r = E.boot_ratio(f(a) if f else a, f(b) if f else b, what); out[k] = dict(ratio=1 + r["gain"], ci95=[1 + r["ci95"][0], 1 + r["ci95"][1]], windows_won=r["windows_won"], n_windows=r["n_windows"])
    return out


def sizes(tag):
    if tag == ours:
        p = json.load(open(f"{RES}/paquet_final_{tag}.json")); mtp = p.get("mtp", {}).get("total_bytes") or json.load(open(f"{RES}/fixed_blocks.json"))["mtp"]["total_bytes"]
        ple = (p.get("ple") or {}).get("real_bytes") or 10240229376
        fam = {}
        try: fam = {k: round(v, 3) for k, v in json.load(open(f"{RES}/vitesse.json"))["points"]["R14"]["bpw"].items()}      # même paquet que F14 (SHA-256 identiques)
        except Exception: pass
        fam["ple"] = round(8 * ple / (160003584 * 128), 3)
        return dict(core=p["text_bytes_real"] + mtp, text=p["text_bytes_real"], mtp=mtp, ple=ple, total=p["text_bytes_real"] + mtp + ple, mtp_in_file=True, source="LUMEN, recette R", families=fam)
    g = json.load(open(f"{RES}/gguf_{tag}.json"))
    return dict(core=g["core_bytes"], text=g["text_bytes"] + g["header_bytes"], mtp=g["mtp_bytes"], ple=g["ple_bytes"], total=g["core_bytes"] + g["ple_bytes"], mtp_in_file=g["mtp_bytes"] > 0,
                source=", ".join(f"{x['prov']['repo']}@{x['prov']['revision'][:8]}:{x['prov']['file']}" for x in g["files"] if x.get("prov")), families={k: round(v["bpw"], 3) for k, v in g["families"].items()},
                rel_err=g["rel_err"], ple_info=g.get("ple"))


P = {t: load(t) for t in tags}; out = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), ours=ours, prose_domains=PROSE, models={})
for t in tags:
    out["models"][t] = dict(name=NOM.get(t, t), sizes=sizes(t), **{part: stats(P[t][part]) for part in ("tout", "dev", "conf")})
    if t != ours: out["models"][t]["vs_ours"] = {part: ratios(P[t][part], P[ours][part]) for part in ("tout", "dev", "conf")}
json.dump(out, open(f"{RES}/classement_gguf.json", "w"), indent=1, ensure_ascii=False)


def f(x, n=3): return ("%.*f" % (n, x)).replace(".", ",")
def ci(c, n=3): return "[%s ; %s]" % (f(c[0], n), f(c[1], n))
def go(b): return f(b / 1e9, 2)
M = out["models"]; L = []
for part, titre in (("tout", "Corpus entier (304 fenêtres : sélection + confirmation)"), ("dev", "Moitié de sélection (150 fenêtres)"), ("conf", "Moitié de confirmation (154 fenêtres)")):
    order = sorted(tags, key=lambda t: M[t][part]["kl_global"])
    L += [f"### {titre}", "", "| Rang | Modèle | Cœur (Go) | Avec la table PLE (Go) | KL globale [IC 95 %] | KL prose | KL code | KL agentique [IC 95 %] | KL des jetons écrits (agentique) | Top-1 |",
          "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, t in enumerate(order):
        s = M[t][part]; z = M[t]["sizes"]
        L.append(f"| {i + 1} | {M[t]['name']} | {go(z['core'])}{'' if z['mtp_in_file'] else ' (sans MTP)'} | {go(z['total'])} | {f(s['kl_global'])} {ci(s['ci_global'])} | {f(s['kl_prose'])} | {f(s['kl_code'])} | "
                 f"{f(s['kl_agentic'])} {ci(s['ci_agentic'])} | {f(s['kl_written'], 4)} | {f(100 * s['top1'], 1)} % |")
    L += ["", f"Rapport de la KL de chaque GGUF à celle de Formic V2 sur les mêmes fenêtres (1,00 = égal ; 2,00 = deux fois plus d'écart au BF16) [IC 95 % apparié] :", "",
          "| Modèle | KL globale | KL prose | KL code | KL agentique | Jetons écrits (agentique) |", "|---|---:|---:|---:|---:|---:|"]
    for t in order:
        if t == ours: continue
        r = M[t]["vs_ours"][part]
        L.append(f"| {M[t]['name']} | " + " | ".join(f"× {f(r[k]['ratio'], 2)} {ci(r[k]['ci95'], 2)}" for k in ("global", "prose", "code", "agentic", "written")) + " |")
    L.append("")
L += ["### Les huit domaines, corpus entier (KL)", "", "| Modèle | " + " | ".join(E.DOMAINS) + " |", "|---|" + "---:|" * len(E.DOMAINS)]
for t in sorted(tags, key=lambda t: M[t]["tout"]["kl_global"]): L.append(f"| {M[t]['name']} | " + " | ".join(f(M[t]["tout"]["by_domain"][d]) for d in E.DOMAINS) + " |")
L += ["", "### Où vont les bits (bits par poids, mesuré dans les fichiers)", "", "| Modèle | experts | expert partagé | DeltaNet | QSA | connexions hyper | tête | embeddings | table PLE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for t in tags:
    fm = M[t]["sizes"]["families"]; L.append(f"| {M[t]['name']} | " + " | ".join(f(fm.get(k, float('nan')), 2) for k in ("experts", "partage", "deltanet", "qsa", "hc", "tete", "embed", "ple")) + " |")
# --- courbe de Formic V2 (points de la grille, même recette) et « taille équivalente » de chaque GGUF : la taille de cœur à laquelle
#     la recette R donne la même KL sur le corpus entier (interpolation linéaire de log KL entre deux points mesurés de la grille : estimé)
import math
GRID = [v for v in ("R10", "R11", "R14", "R15", "R18", "R21", "R23") if os.path.exists(f"{PW}/dev_{v}.pt") and os.path.exists(f"{SEALED}/perwin_conf_{v}.pt")]
curve = []
for v in GRID:
    per = load(v)["tout"]; sm = E.summarize(per, "x"); core = json.load(open(f"{RES}/variant_{v}.json"))["info"]["core_bytes_real"]
    curve.append(dict(vid=v, core=core, kl_global=sm["kl_macro"], kl_agentic=sm["by_domain"]["agentic"]["kl"], kl_written=sm["agentic"]["written"]["kl"]))
curve.sort(key=lambda c: c["core"]); out["formic_curve"] = curve
def equiv(key, val):
    pts = [(c["core"], math.log(c[key])) for c in curve]; y = math.log(val)
    if y > pts[0][1]: return None, "< %s" % go(pts[0][0])
    if y < pts[-1][1]: return None, "> %s" % go(pts[-1][0])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y1 <= y <= y0: x = x0 + (y0 - y) / (y0 - y1) * (x1 - x0); return x, go(x)
    return None, "?"
if len(curve) >= 2:
    L += ["", "### Courbe de Formic V2 (points de la grille, même recette, corpus entier) et taille équivalente de chaque GGUF", "",
          "| Cœur Formic V2 (Go) | " + " | ".join(go(c["core"]) for c in curve) + " |", "|---|" + "---:|" * len(curve),
          "| KL globale | " + " | ".join(f(c["kl_global"]) for c in curve) + " |", "| KL agentique | " + " | ".join(f(c["kl_agentic"]) for c in curve) + " |",
          "| KL des jetons écrits (agentique) | " + " | ".join(f(c["kl_written"], 4) for c in curve) + " |", "",
          "Taille de cœur à laquelle Formic V2 donne la même KL que le GGUF (**estimé** : interpolation entre deux points mesurés de la grille) :", "",
          "| GGUF | Son cœur (Go) | Cœur Formic V2 de même KL globale (Go) | Octets en plus chez le GGUF | Cœur Formic V2 de même KL agentique (Go) |", "|---|---:|---:|---:|---:|"]
    out["equivalent"] = {}
    for t in sorted(tags, key=lambda t: M[t]["tout"]["kl_global"]):
        if t == ours: continue
        xg, sg = equiv("kl_global", M[t]["tout"]["kl_global"]); xa, sa = equiv("kl_agentic", M[t]["tout"]["kl_agentic"]); z = M[t]["sizes"]["core"]
        out["equivalent"][t] = dict(core=z, formic_core_same_global=xg, formic_core_same_agentic=xa)
        L.append(f"| {M[t]['name']} | {go(z)} | {sg} | " + (f"+{f(100 * (z / xg - 1), 0)} %" if xg else "—") + f" | {sa} |")
    json.dump(out, open(f"{RES}/classement_gguf.json", "w"), indent=1, ensure_ascii=False)
# --- appels d'outil (246 tâches, génération gloutonne) : même contrôle que la grille
tc = {}
for t in ["BF16"] + tags:
    fp = f"{RES}/toolcalls_{t}.json"
    if os.path.exists(fp): tc[t] = json.load(open(fp)).get("score")
if any(tc.get(t) for t in tags):
    L += ["", "### Appels d'outil (246 tâches)", "", "| Modèle | Appel bien formé | Bon outil | Appel valide (bon outil, arguments conformes) | Même appel que le BF16 |", "|---|---:|---:|---:|---:|"]
    for t in ["BF16"] + sorted(tags, key=lambda t: M[t]["tout"]["kl_global"]):
        sc = tc.get(t)
        if not sc: continue
        L.append(f"| {'BF16 (professeur)' if t == 'BF16' else M[t]['name']} | {f(100 * sc['parse'], 1)} % | {f(100 * sc['outil'], 1)} % | {f(100 * sc['valide'], 1)} % | " + (f"{f(100 * sc['comme_bf16'], 1)} %" if t != "BF16" and sc.get("comme_bf16") is not None else "—") + " |")
    out["toolcalls"] = tc; json.dump(out, open(f"{RES}/classement_gguf.json", "w"), indent=1, ensure_ascii=False)
open(DOC, "w").write("\n".join(L) + "\n"); print("\n".join(L))
