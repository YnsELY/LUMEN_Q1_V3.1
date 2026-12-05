"""Formic V2 — taux d'acceptation de la spéculation MTP (mandat § 7.3). Nouveau fichier.
Utilise l'implémentation NATIVE de Transformers 5.26.0 : `MtpModel` (modeling_layers.py, disposition « Qwen4 » : fc_embedding,
fc_hidden, mélangeur hyper dédié) et `generate(use_mtp=True)` (MTPCandidateGenerator : 1 jeton proposé par passe du modèle principal).
Le MTP quantifié est obtenu en appliquant aux poids chargés la recette du bloc fixe (E8 au plus proche, même multiplicateur que
jobs/005_fixed_blocks.py : même fonction, mêmes poids que les fichiers FE8 de fixed_mtp).
Mesure : par invite, jetons générés K et passes du modèle principal après le pré-remplissage F ; jetons par passe = K / F ;
taux d'acceptation = K / F − 1 (part des jetons proposés acceptés). Ce n'est pas une vitesse."""
import json, time, torch
import formic_q as fq

S = globals().get("S") or {}
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"


def patch(quant, mu=None):
    """quant=True : poids du MTP remplacés par leur version E8 au plus proche. mu=None : multiplicateur du bloc fixe (4 bpw visés)."""
    from transformers.modeling_layers import MtpModel
    if "orig" not in S: S["orig"] = MtpModel.from_pretrained.__func__
    if mu is None: mu = json.load(open(RES + "/fixed_blocks.json"))["mtp"]["multiplier"]
    def patched(cls, main_model, device_map=None, **kw):
        m = S["orig"](cls, main_model, device_map=device_map, **kw); n_q = 0; bits = 0.0
        if quant:
            tied = {id(p) for p in main_model.parameters()}
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if id(p) in tied or n.endswith("mlp.gate.weight"): continue
                    if p.dim() >= 2 and p.numel() >= 2 ** 20 and p.shape[-1] % 8 == 0:
                        w = p.reshape(-1, p.shape[-1]).float(); r = fq.row_steps(w, mu); Qd, h = fq.quantize_rtn(w, r); p.copy_(Qd.to(p.dtype).view(p.shape)); n_q += p.numel()
                        bits += fq.bits_from_hist(h) + 16 * w.shape[0]
        S["last_mtp"] = dict(quant=quant, multiplier=mu if quant else None, params_quantized=n_q, ideal_bpw=(bits / n_q if n_q else None), params=sum(p.numel() for p in m.parameters()))
        return m
    MtpModel.from_pretrained = classmethod(patched)


@torch.no_grad()
def measure(model, tok, prompts, max_new=96, quant_mtp=False, log=print, mu=None):
    patch(quant_mtp, mu); lm = model.model.language_model; res = []; t0 = time.time()
    calls = []
    h = lm.register_forward_hook(lambda m, a, kw, out: calls.append(int(kw["inputs_embeds"].shape[1]) if kw.get("inputs_embeds") is not None else -1), with_kwargs=True)
    try:
        for p in prompts:
            calls.clear(); x = torch.tensor([p["ids"]], device="cuda")
            o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False, use_mtp=True, pad_token_id=248044, eos_token_id=[248046, 248044])
            k = int(o.shape[1] - x.shape[1]); f = len(calls) - 1
            res.append(dict(kind=p["kind"], new=k, passes=f, tokens_per_pass=k / max(f, 1), widths=sorted(set(calls[1:]))))
    finally:
        h.remove()
    K = sum(r["new"] for r in res); F = sum(r["passes"] for r in res); by = {}
    for r in res: d = by.setdefault(r["kind"], [0, 0]); d[0] += r["new"]; d[1] += r["passes"]
    out = dict(prompts=len(res), new_tokens=K, main_passes=F, tokens_per_pass=K / max(F, 1), acceptance=K / max(F, 1) - 1, mtp=S.get("last_mtp"),
               by_kind={k: dict(tokens_per_pass=v[0] / max(v[1], 1), acceptance=v[0] / max(v[1], 1) - 1, new_tokens=v[0]) for k, v in by.items()}, seconds=time.time() - t0, per_prompt=res)
    log("  MTP %s : %d jetons en %d passes -> %.3f jetons par passe, acceptation %.1f %% ; %s ; %.0fs" % (
        ("quantifié %.2f bpw" % (S["last_mtp"]["ideal_bpw"] or 0)) if quant_mtp else "BF16", K, F, out["tokens_per_pass"], 100 * out["acceptance"], {k: round(100 * v["acceptance"], 1) for k, v in out["by_kind"].items()}, out["seconds"]))
    return out


def make_prompts(tok, n_tool=16, n_chat=12, n_reason=12):
    D = "/workspace/work_v2/data"; P = []
    tasks = [json.loads(l) for l in open(f"{D}/toolcall_tasks.jsonl")]
    for t in tasks[:n_tool]: P.append(dict(kind="appel_outil", ids=tok.apply_chat_template(t["messages"], tools=t["tools"], add_generation_prompt=True, tokenize=True, reasoning_effort=t["effort"])))
    gen = [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]
    for g in [g for g in gen if g["domain"] == "conversation" and g["part"] == "dev"][:n_chat]:
        P.append(dict(kind="conversation", ids=tok.apply_chat_template(g["messages"], tools=None, add_generation_prompt=True, tokenize=True, reasoning_effort="off")))
    for g in [g for g in gen if g["domain"] == "reasoning" and g["part"] == "dev"][:n_reason]:
        P.append(dict(kind="raisonnement", ids=tok.apply_chat_template(g["messages"], tools=None, add_generation_prompt=True, tokenize=True, reasoning_effort="high")))
    return P
