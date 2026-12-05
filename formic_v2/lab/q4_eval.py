"""Formic V2 — protocole P-Q, cache du professeur, évaluation (dérivé de formic_inkling/lab/ink_eval.py : teacher_cache,
evaluate, summarize, boot_ratio ; et de jobs/014_diag_agentic.py pour la KL par segment). Exécuté dans le serveur (S partagé).

KL(professeur ‖ élève) exacte sur les 248 320 entrées du vocabulaire, en nats, par position ; le professeur est rejoué depuis
ses états finaux (sortie de `hyper_connection_mixer`, 2048) mis en cache aux positions notées, avec SA tête d'origine (copie
BF16 gelée). Pas de softcap dans Qwen4. Même découpage en lots pour le professeur et l'élève (fenêtres brutes de 2048 par 8,
tout le reste une fenêtre à la fois) : les deux passent par le même graphe.
Position t notée = prédiction du jeton t+1 ; son segment est celui du jeton prédit.
"""
import os, json, time, math, random
import torch, torch.nn.functional as F

S = globals().get("S") or {}
D = "/workspace/work_v2/data"; SEALED = "/workspace/work_v2/sealed"; RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
SEG = ["raw", "model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]
DOMAINS = ["agentic", "reasoning", "code", "math", "conversation", "multilingual", "encyclopedic", "long"]
os.makedirs(SEALED, exist_ok=True)


def init(model, tok):
    S["model"] = model; S["tok"] = tok; S["lm"] = model.model.language_model
    if "T_head" not in S: S["T_head"] = model.lm_head.weight.detach().clone()          # tête du professeur, gelée
    return S


def load_protocol(part):
    S.setdefault("pq", {})[part] = torch.load(f"{D}/pq_{part}.pt")
    return len(S["pq"][part])


def _batches(W):
    """Ordre et lots fixes : fenêtres brutes de 2048 par 8, les autres seules."""
    raw = [i for i, w in enumerate(W) if w["kind"] == "raw" and len(w["ids"]) == 2048]
    oth = [i for i, w in enumerate(W) if not (w["kind"] == "raw" and len(w["ids"]) == 2048)]
    return [raw[i:i + 8] for i in range(0, len(raw), 8)] + [[i] for i in oth]


@torch.no_grad()
def _final_states(W, idx):
    x = torch.tensor([W[i]["ids"] for i in idx], device="cuda", dtype=torch.long)
    h = S["lm"](input_ids=x).last_hidden_state
    return [h[k, W[i]["score_from"]:len(W[i]["ids"]) - 1] for k, i in enumerate(idx)]


@torch.no_grad()
def teacher_cache(part, force=False):
    """États finaux du professeur aux positions notées (appeler avec les poids du professeur, table PLE comprise)."""
    path = f"{D}/pq_{part}_teacher.pt"
    if os.path.exists(path) and not force:
        S.setdefault("teach", {})[part] = torch.load(path); return "chargé"
    W = S["pq"][part]; out = [None] * len(W); t0 = time.time()
    for idx in _batches(W):
        for i, h in zip(idx, _final_states(W, idx)): out[i] = h.to("cpu", copy=True)
    S.setdefault("teach", {})[part] = out; torch.save(out, path)
    return "construit en %.0fs" % (time.time() - t0)


@torch.no_grad()
def _kl_rows(h, ht, head_s, chunk=768):
    kw = []; aw = []
    for j in range(0, h.shape[0], chunk):
        lps = F.log_softmax(F.linear(h[j:j + chunk], head_s).float(), -1)
        lpt = F.log_softmax(F.linear(ht[j:j + chunk], S["T_head"]).float(), -1)
        kw.append((lpt.exp() * (lpt - lps)).sum(-1)); aw.append(lps.argmax(-1) == lpt.argmax(-1))
        del lps, lpt
    return torch.cat(kw), torch.cat(aw)


@torch.no_grad()
def evaluate(part, rows=None):
    """Évalue le modèle courant sur les fenêtres `rows` de la partie. Retourne la liste par fenêtre (kl_vec, agree_vec sur CPU)."""
    W = S["pq"][part]; T = S["teach"][part]; model = S["model"]; per = {}
    keep = None if rows is None else set(rows)
    for idx in _batches(W):
        if keep is not None and not (set(idx) & keep): continue
        for i, h in zip(idx, _final_states(W, idx)):
            kw, aw = _kl_rows(h, T[i].cuda(), model.lm_head.weight)
            w = W[i]; s0 = w["score_from"]; n = len(w["ids"])
            lab = torch.tensor(w["lab"][s0 + 1:n]); wr = torch.tensor(w["written"][s0 + 1:n], dtype=torch.bool)
            per[i] = dict(row=i, domain=w["domain"], subtype=w["subtype"], kind=w["kind"], n=int(kw.numel()), kl=float(kw.mean()), agree=float(aw.float().mean()),
                          kl_vec=kw.float().cpu(), ag_vec=aw.cpu(), lab=lab, written=wr)
    return [per[i] for i in sorted(per) if keep is None or i in keep]


def lite_rows(part, k=3):
    """Sous-ensemble de criblage : une fenêtre sur k dans chaque domaine (ordre du protocole)."""
    W = S["pq"][part]; seen = {}; out = []
    for i, w in enumerate(W):
        c = seen.get(w["domain"], 0); seen[w["domain"]] = c + 1
        if c % k == 0: out.append(i)
    return out


def _wmean(ws, key="kl_vec", mask=None):
    num = 0.0; den = 0
    for w in ws:
        v = w[key].double() if mask is None else w[key].double()[mask(w)]
        num += float(v.sum()); den += int(v.numel())
    return (num / den if den else float("nan")), den


def summarize(per, name):
    out = dict(protocol=name, windows=len(per), positions=sum(w["n"] for w in per))
    bydom = {}
    for d in DOMAINS:
        ww = [w for w in per if w["domain"] == d]
        if not ww: continue
        kl, n = _wmean(ww); ag, _ = _wmean(ww, "ag_vec")
        allk = torch.cat([w["kl_vec"] for w in ww]).double()
        bydom[d] = dict(kl=kl, agree=ag, positions=n, windows=len(ww), kl_p99=float(torch.quantile(allk[torch.randperm(allk.numel())[:2_000_000]], 0.99)))
    out["by_domain"] = bydom
    out["kl_macro"] = sum(v["kl"] for v in bydom.values()) / len(bydom)                    # KL globale = moyenne des domaines
    out["kl_token"], _ = _wmean(per); out["agree_token"], _ = _wmean(per, "ag_vec")
    ag = [w for w in per if w["domain"] == "agentic"]
    if ag:
        seg = {}
        for si, sn in enumerate(SEG):
            kl, n = _wmean(ag, mask=lambda w, si=si: w["lab"] == si)
            if n: seg[sn] = dict(kl=kl, positions=n, agree=_wmean(ag, "ag_vec", mask=lambda w, si=si: w["lab"] == si)[0])
        klw, nw = _wmean(ag, mask=lambda w: w["written"]); klr, nr = _wmean(ag, mask=lambda w: ~w["written"])
        out["agentic"] = dict(kl=bydom["agentic"]["kl"], by_segment=seg, written=dict(kl=klw, positions=nw), read=dict(kl=klr, positions=nr),
                              by_kind={k: dict(kl=_wmean([w for w in ag if w["kind"] == k])[0], windows=sum(w["kind"] == k for w in ag)) for k in sorted(set(w["kind"] for w in ag))},
                              by_subtype={k: dict(kl=_wmean([w for w in ag if w["subtype"] == k])[0], windows=sum(w["subtype"] == k for w in ag)) for k in sorted(set(w["subtype"] for w in ag))})
    wr_all, nwa = _wmean(per, mask=lambda w: w["written"])
    out["written_all_domains"] = dict(kl=wr_all, positions=nwa)
    out["per_window"] = [dict(row=w["row"], domain=w["domain"], subtype=w["subtype"], kind=w["kind"], n=w["n"], kl=w["kl"], agree=w["agree"]) for w in per]
    return out


def _stat(per, rows, what):
    ww = [per[r] for r in rows]
    if what == "macro":
        ks = []
        for d in DOMAINS:
            x = [w for w in ww if w["domain"] == d]
            if x: ks.append(_wmean(x)[0])
        return sum(ks) / len(ks)
    if what == "token": return _wmean(ww)[0]
    if what.startswith("seg:"):
        si = SEG.index(what[4:]); return _wmean([w for w in ww if w["domain"] == "agentic"], mask=lambda w: w["lab"] == si)[0]
    if what == "agentic_written": return _wmean([w for w in ww if w["domain"] == "agentic"], mask=lambda w: w["written"])[0]
    return _wmean([w for w in ww if w["domain"] == what])[0]


def _win_sums(per, what):
    """Par fenêtre : (domaine, somme des KL, nombre de positions) pour la statistique `what` (moyenne par position = somme / nombre)."""
    out = {}
    for w in per:
        if what in ("macro", "token"): v = w["kl_vec"]
        elif what.startswith("seg:"):
            if w["domain"] != "agentic": continue
            v = w["kl_vec"][w["lab"] == SEG.index(what[4:])]
        elif what == "agentic_written":
            if w["domain"] != "agentic": continue
            v = w["kl_vec"][w["written"]]
        else:
            if w["domain"] != what: continue
            v = w["kl_vec"]
        out[w["row"]] = (w["domain"], float(v.double().sum()), int(v.numel()))
    return out


def _boot(A, B, what, n, seed):
    """Bootstrap des fenêtres, stratifié par domaine, vectorisé (numpy). A, B : sorties de _win_sums (B None = une seule série).
    Retourne (valeur ponctuelle a, b, tirages a, tirages b). Implémentation du 05/12 00:30 UTC : mêmes définitions que la version
    en boucle utilisée jusque-là (2000 tirages, graine 0, stratification par domaine, appariement par fenêtre), générateur numpy."""
    import numpy as np
    rows = [r for r in A if (B is None or r in B)]; strata = {}
    for r in rows: strata.setdefault(A[r][0], []).append(r)
    rng = np.random.default_rng(seed); doms = sorted(strata)
    def agg(S_, idx=None):
        nums, dens = [], []
        for d in doms:
            num = np.array([S_[r][1] for r in strata[d]]); den = np.array([S_[r][2] for r in strata[d]], dtype=np.float64)
            if idx is None: nums.append(num.sum(keepdims=True)); dens.append(den.sum(keepdims=True))
            else: nums.append(num[idx[d]].sum(1)); dens.append(den[idx[d]].sum(1))
        nums = np.stack(nums); dens = np.stack(dens)                       # [domaines, tirages]
        if what == "macro": return (nums / np.maximum(dens, 1e-30)).mean(0)
        return nums.sum(0) / np.maximum(dens.sum(0), 1e-30)
    idx = {d: rng.integers(0, len(strata[d]), size=(n, len(strata[d]))) for d in doms}
    pa = float(agg(A)[0]); ba = agg(A, idx)
    if B is None: return pa, None, ba, None, len(rows)
    return pa, float(agg(B)[0]), ba, agg(B, idx), len(rows)


def boot_ratio(a, b, what="agentic", n=2000, seed=0):
    """Rapport des KL a/b − 1 (a = variante, b = référence), bootstrap apparié des fenêtres, stratifié par domaine."""
    import numpy as np
    A = _win_sums(a, what); B = _win_sums(b, what); pa, pb, ba, bb, nw = _boot(A, B, what, n, seed)
    ok = bb > 0; r = np.sort(ba[ok] / bb[ok] - 1)
    KA = {w["row"]: w["kl"] for w in a}; KB = {w["row"]: w["kl"] for w in b}
    return dict(what=what, gain=pa / pb - 1, ci95=[float(r[int(.025 * len(r))]), float(r[int(.975 * len(r)) - 1])], n_windows=nw,
                windows_won=sum(KA[r_] < KB[r_] for r_ in A if r_ in B))


def boot_ci(per, what="agentic", n=2000, seed=0):
    """IC 95 % d'une KL (bootstrap des fenêtres, stratifié par domaine)."""
    import numpy as np
    A = _win_sums(per, what); pa, _, ba, _, nw = _boot(A, None, what, n, seed); r = np.sort(ba)
    return dict(what=what, value=pa, ci95=[float(r[int(.025 * len(r))]), float(r[int(.975 * len(r)) - 1])])


def save_per(per, path):
    torch.save([dict(row=w["row"], domain=w["domain"], subtype=w["subtype"], kind=w["kind"], n=w["n"], kl=w["kl"], agree=w["agree"],
                     kl_vec=w["kl_vec"].half(), ag_vec=w["ag_vec"], lab=w["lab"].to(torch.uint8), written=w["written"]) for w in per], path)


def load_per(path):
    per = torch.load(path)
    for w in per: w["kl_vec"] = w["kl_vec"].float(); w["lab"] = w["lab"].long()
    return per


def report(vid, part="dev", info=None, rows=None, save=True):
    """Sélection (dev) : imprimée et enregistrée dans results/. Confirmation (conf) : scellée, jamais imprimée."""
    per = evaluate(part, rows); r = summarize(per, "P-Q-" + part); r["info"] = info or {}; r["vid"] = vid
    r["ci"] = dict(agentic=boot_ci(per, "agentic"), macro=boot_ci(per, "macro"))
    if part == "dev":
        if save:
            json.dump(r, open(f"{RES}/pq_dev_{vid}.json", "w"), indent=1); save_per(per, f"/workspace/work_v2/perwin/dev_{vid}.pt")
        print("[%s] %s" % (vid, short(r)), flush=True)
    else:
        json.dump(r, open(f"{SEALED}/pq_conf_{vid}.json", "w"), indent=1); save_per(per, f"{SEALED}/perwin_conf_{vid}.pt")
        print("[%s] confirmation évaluée et scellée (%d fenêtres), non affichée" % (vid, len(per)), flush=True)
    return r, per


def short(r):
    s = "%s KL agentique=%.5f [%.5f ; %.5f] | globale (moy. domaines)=%.5f | par jeton=%.5f | top1=%.2f%%" % (
        r["protocol"], r["by_domain"]["agentic"]["kl"], r["ci"]["agentic"]["ci95"][0], r["ci"]["agentic"]["ci95"][1], r["kl_macro"], r["kl_token"], 100 * r["agree_token"])
    s += "\n      domaines : " + " ".join("%s:%.4f" % (k[:6], v["kl"]) for k, v in r["by_domain"].items())
    if "agentic" in r:
        s += "\n      agentique par segment : " + " ".join("%s:%.4f(%d)" % (k, v["kl"], v["positions"]) for k, v in r["agentic"]["by_segment"].items())
        s += "\n      écrit par le modèle : %.5f (%d) ; lu : %.5f (%d) ; %s" % (r["agentic"]["written"]["kl"], r["agentic"]["written"]["positions"], r["agentic"]["read"]["kl"], r["agentic"]["read"]["positions"],
                                                                            " ".join("%s:%.4f" % (k, v["kl"]) for k, v in r["agentic"]["by_kind"].items()))
    return s
