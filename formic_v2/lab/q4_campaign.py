"""Formic V2 — enchaînement d'une variante : budget -> passe -> sélection (dev) -> confirmation scellée -> relecture du paquet.
Nouveau fichier ; reprend l'enchaînement des jobs formic_inkling/jobs/006_L0.py et 011_V4.py (calage, passe, rapport, scellement).

Budget du « cœur en VRAM » (mandat § 6.1) = octets RÉELS des fichiers FE8 des matrices E8 du texte + petits tenseurs bruts (BF16)
+ bloc MTP (fichiers réels de fixed_mtp). La table PLE et la Vision sont hors du cœur, à recette fixe.
"""
import os, sys, json, time, math, shutil
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC

S = globals().get("S") or {}
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; D = "/workspace/work_v2/data"
E8_FAMS = ("experts", "partage", "deltanet", "qsa", "embed", "tete")          # toujours en E8
OPT_FAMS = ("hc", "indexeur", "ple_proj")                                     # E8 si un multiplicateur est donné, sinon BF16 bit à bit


def mtp_bytes(): return json.load(open(RES + "/fixed_blocks.json"))["mtp"]["total_bytes"]


def raw_bytes(model, mult):
    """Octets des petits tenseurs écrits bit à bit en BF16 pour ce choix de familles (2 octets par poids + ~90 octets par fichier)."""
    import q4_model
    nb = 0
    for n, p in model.named_parameters():
        if n.startswith("model.visual") or "ngram_embedding" in n or ".mlp.experts." in n: continue
        f = q4_model.family(n) if not n.startswith("lm_head") else "tete"
        if ".in_proj_a." in n or ".in_proj_b." in n: f = "petits"      # écrits bit à bit par la passe (correctif du 04/12 23:50 UTC, voir decisions_log.md)
        if f in E8_FAMS or (f in OPT_FAMS and mult.get(f) is not None): continue
        nb += 2 * p.numel() + 90
    return nb


def make_spec(model, core_bytes, rel, ratio=None, extra=None, absorb=False):
    """rel : {famille: facteur relatif du multiplicateur} ; une famille optionnelle absente de rel reste en BF16.
    Retourne la spec dont les multiplicateurs visent `core_bytes` octets réels pour le cœur."""
    mult0 = {f: (1.0 if f in rel else None) for f in E8_FAMS + OPT_FAMS}
    target_bits = 8 * (core_bytes - raw_bytes(model, mult0) - mtp_bytes())
    m, est = Q.solve_mult(target_bits, rel, ratio)
    spec = dict(mult={f: (m * rel[f] if f in rel else None) for f in E8_FAMS + OPT_FAMS}, bs=16, base_mult=m, rel=rel, core_budget_bytes=core_bytes,
                est_e8_bits=est, ratio_used=ratio or {})
    if absorb:          # la tête absorbe le reliquat : octets du texte visés = cœur − MTP ; réserve = petits tenseurs écrits après la tête
        spec.update(budget_bytes=core_bytes - mtp_bytes(), reserve_bytes=raw_bytes(model, mult0), head_ratio=(ratio or {}).get("tete", 1.0))
    spec.update(extra or {})
    return spec


def ratios_from_pass(vid):
    """Rapports bits LDLQ réels (idéal de la passe) / bits estimés au plus proche, par famille, mesurés sur une passe."""
    info = json.load(open(f"{Q.PKG_ROOT}/{vid}.pass.json"))["info"]; out = {}
    for f, b in info["ideal_bits_bykind"].items():
        mu = info["mult_head"] if f == "tete" else info["spec"]["mult"].get(f)
        if mu is None or f not in Q.S["curves"]["fam"]: continue
        c = Q.S["curves"]["fam"][f]; est = Q.fam_bits(f, mu) - 8 * 160 * c["mats"]
        out[f] = (b - 16 * c["rows"]) / (est - 16 * c["rows"])
    return out


def keep_student(model):
    """Copie en RAM des poids de l'élève courant (hors Vision et table PLE) pour les diagnostics par famille."""
    t = time.time(); S["stu"] = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if not n.startswith("model.visual") and "ngram_embedding" not in n}
    return time.time() - t


@torch.no_grad()
def put_student(model, pred):
    for n, p in model.named_parameters():
        if n in S["stu"] and pred(n): p.copy_(S["stu"][n].to(p.device))


def run_variant(vid, spec, X, model, tok, ple=None, conf=True, toolcalls=False, keep_pkg=False, keep_stu=False, verify=True, log=print, tokw=None):
    """Exécute une variante complète. ple : (mode, valeur) de la table PLE de l'élève (None = table du professeur)."""
    t0 = time.time(); lm = model.model.language_model; out = dict(vid=vid, spec=spec, ple=ple)
    if S.pop("stu", None) is not None:          # libère la copie RAM de l'élève précédent (71 Go) avant de décharger les couches
        import gc; gc.collect()
    Q.restore_teacher(log=log)
    if ple: P.install(lm, *ple)
    else: P.uninstall()
    Q.S["tokw"] = tokw
    info, cov = Q.run_pass(vid, spec, X, log=log)
    Q.S["tokw"] = None
    core = info["text_bytes_real"] + mtp_bytes()
    info["core_bytes_real"] = core; info["core_budget_bytes"] = spec.get("core_budget_bytes"); info["core_dev_rel"] = core / spec["core_budget_bytes"] - 1 if spec.get("core_budget_bytes") else None
    log(f"[{vid}] cœur réel {core} octets ({core / 1e9:.4f} Go)" + (f", écart au budget {100 * info['core_dev_rel']:+.3f} %" if info["core_dev_rel"] is not None else ""))
    r, per = E.report(vid, "dev", info=info); out["dev"] = {k: v for k, v in r.items() if k != "per_window"}
    if conf: E.report(vid, "conf", info=info)
    if verify: out["reread"] = Q.verify_package(f"{Q.PKG_ROOT}/{vid}", log=log)
    if toolcalls:
        tasks = [json.loads(l) for l in open(f"{D}/toolcall_tasks.jsonl")]; ref = json.load(open(f"{RES}/toolcalls_BF16.json"))["results"]
        res = TC.run(model, tok, tasks); sc = TC.score(res, tasks, ref); out["toolcalls"] = sc
        json.dump(dict(score=sc, results=res), open(f"{RES}/toolcalls_{vid}.json", "w"), ensure_ascii=False, indent=0)
        log(f"[{vid}] appels d'outil : " + str({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items() if k != "counts"}))
    if keep_stu: log(f"[{vid}] élève copié en RAM en {keep_student(model):.0f}s")
    # manifeste conservé, fichiers supprimés sauf demande (un seul paquet candidat à la fois sur le disque)
    pkg = f"{Q.PKG_ROOT}/{vid}"; os.makedirs(RES + "/manifests", exist_ok=True)
    shutil.copy(pkg + "/manifest.json", f"{RES}/manifests/manifest_{vid}.json")
    if not keep_pkg: shutil.rmtree(pkg); out["package_deleted"] = True
    out["info"] = info; out["seconds_total"] = time.time() - t0
    out["coverage_under"] = info["under_threshold"]
    json.dump(out, open(f"{RES}/variant_{vid}.json", "w"), indent=1)
    shutil.copy(f"{Q.PKG_ROOT}/{vid}.pass.json", f"{RES}/pass_{vid}.json")
    log(f"[{vid}] variante terminée en {out['seconds_total']:.0f}s")
    return out, per


def compare(vid, ref, part="dev", log=print):
    """Rapports KL(vid)/KL(ref) − 1 avec IC 95 % apparié (agentique, globale, écrit par le modèle, segments, domaines)."""
    a = E.load_per(f"/workspace/work_v2/perwin/{part}_{vid}.pt"); b = E.load_per(f"/workspace/work_v2/perwin/{part}_{ref}.pt"); out = {}
    for what in ["agentic", "macro", "token", "agentic_written", "seg:tool_response", "seg:tools_decl", "seg:system", "seg:special", "seg:user", "seg:model_text", "seg:model_thinking", "seg:model_tool_call"] + [d for d in E.DOMAINS if d != "agentic"]:
        try: out[what] = E.boot_ratio(a, b, what)
        except Exception as e: out[what] = dict(error=str(e))
    s = f"[{vid} contre {ref}] " + " | ".join("%s %+.1f %% [%+.1f ; %+.1f]" % (k, 100 * v["gain"], 100 * v["ci95"][0], 100 * v["ci95"][1]) for k, v in out.items() if "gain" in v and k in ("agentic", "macro", "token", "agentic_written", "seg:tool_response"))
    log(s); log("      domaines : " + " ".join("%s %+.1f%%" % (k[:6], 100 * v["gain"]) for k, v in out.items() if "gain" in v and k in E.DOMAINS))
    rule = dict(agentic_improves=out["agentic"]["ci95"][1] < 0, global_not_degraded=out["macro"]["ci95"][0] <= 0)
    rule["retained"] = rule["agentic_improves"] and rule["global_not_degraded"]; out["rule"] = rule
    log(f"      règle : baisse agentique au-delà de l'IC = {rule['agentic_improves']} ; globale non dégradée = {rule['global_not_degraded']} -> retenue = {rule['retained']}")
    json.dump(out, open(f"{RES}/compare_{vid}_vs_{ref}_{part}.json", "w"), indent=1)
    return out
