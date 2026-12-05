TAG = "F14"
# Formic V2 — sorties de référence du bloc MTP pour le portage du moteur. Même graphe et mêmes poids que jobs/150 (paquet F14 relu
# depuis coeur.tar, table PLE à 4 bits) ; bloc MTP quantifié comme dans le paquet (E8 au plus proche, 4 bpw : lab/q4_mtp.patch).
# Génération gloutonne avec `generate(use_mtp=True)` de Transformers 5.26.0 sur trois des séquences de jobs/150. Pour CHAQUE appel du
# bloc MTP : jetons d'entrée, positions, états finaux du modèle principal reçus, jeton proposé et ses 64 meilleurs logits ; pour les
# trois premiers appels, entrée et sortie de chaque module feuille du bloc. Le cache du bloc MTP dépend de tous les appels
# précédents : la suite complète des appels est donc enregistrée, dans l'ordre.
import os, sys, json, time, importlib, hashlib
import numpy as np, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, q4_campaign as C, q4_agent as A, gguf_load as G, q4_load_pkg as LP, q4_mtp as M
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
OUT = "/workspace/export/formic_v2_references_moteur"; GIT = "/workspace/LUMEN_Q1_V3.1/formic_v2/results/moteur_refs"; RES = C.RES
src = open("/workspace/LUMEN_Q1_V3.1/formic_v2/jobs/150_references_moteur.py").read()
ns = {}; exec(src[src.index("PROSE = ("):src.index("def bf16(t):")], {"A": A}, ns); PROSE, CODE, AGENT = ns["PROSE"], ns["CODE"], ns["AGENT"]
from transformers.modeling_layers import MtpModel
lm = model.model.language_model; t0 = time.time(); REC = dict(d={}, meta={}, call=0, hooks=[], detail=3)


def arr(t):
    t = t.detach()
    if t.dtype == torch.bfloat16: return "bf16", t.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
    if t.is_floating_point(): return "f32", t.float().cpu().numpy()
    return "i64", t.cpu().numpy().astype(np.int64)


def put(name, t):
    if not torch.is_tensor(t) or t.numel() == 0: return
    if t.is_floating_point() and t.shape[-1] == 248320:                                   # logits : 64 meilleurs
        v, i = torch.topk(t.float().reshape(-1, 248320), 64, dim=-1)
        REC["d"][f"{name}.top64.values|f32"] = v.cpu().numpy(); REC["d"][f"{name}.top64.ids|i32"] = i.cpu().numpy().astype(np.int32); return
    if t.numel() > 6_000_000: REC["meta"][name] = dict(shape=list(t.shape), skipped="trop gros"); return
    kind, a = arr(t); k = name; n = 1
    while f"{k}|{kind}" in REC["d"]: n += 1; k = f"{name}#{n}"
    REC["d"][f"{k}|{kind}"] = a; REC["meta"][k] = dict(shape=list(a.shape), dtype=kind)


def instrument(m):
    def pre(mod, args, kwargs):
        c = REC["call"]; names = ["input_ids", "last_hidden_states", "attention_mask", "position_ids"]
        vals = dict(zip(names, args)); vals.update({k: v for k, v in kwargs.items() if k in names})
        for k, v in vals.items():
            if torch.is_tensor(v): put(f"call{c:03d}.{k}", v)
    def post(mod, args, kwargs, out):
        c = REC["call"]
        for j, o in enumerate(out if isinstance(out, (tuple, list)) else [out]):
            if torch.is_tensor(o): put(f"call{c:03d}.out{j}", o)
        REC["call"] = c + 1
    m.register_forward_pre_hook(pre, with_kwargs=True); m.register_forward_hook(post, with_kwargs=True)
    for n, sub in m.layers.named_modules():
        if not n or len(list(sub.children())) > 0 or type(sub).__name__ == "SiLUActivation": continue
        def lpre(mod, args, kwargs, n=n):
            x = args[0] if args else kwargs.get("hidden_states", kwargs.get("input"))
            if REC["call"] < REC["detail"] and torch.is_tensor(x): put(f"call{REC['call']:03d}.layers.{n}|in", x)
        def lpost(mod, args, kwargs, out, n=n):
            if REC["call"] >= REC["detail"]: return
            for j, o in enumerate(out if isinstance(out, (tuple, list)) else [out]):
                if torch.is_tensor(o): put(f"call{REC['call']:03d}.layers.{n}|out" + (str(j) if isinstance(out, (tuple, list)) else ""), o)
        sub.register_forward_pre_hook(lpre, with_kwargs=True); sub.register_forward_hook(lpost, with_kwargs=True)
    REC["modules"] = [(n, type(s).__name__, list(getattr(s, "weight").shape) if getattr(s, "weight", None) is not None else None) for n, s in m.named_modules() if n.count(".") <= 3]
    return m


M.patch(True); quantified = MtpModel.from_pretrained.__func__
def with_taps(cls, main_model, device_map=None, **kw): return instrument(quantified(cls, main_model, device_map=device_map, **kw))
MtpModel.from_pretrained = classmethod(with_taps)


@torch.no_grad()
def run(name, ids, new_tokens):
    REC.update(d={}, meta={}, call=0); x = torch.tensor([ids], device="cuda"); passes = []
    h = lm.register_forward_hook(lambda m, a, kw, out: passes.append(int(kw["inputs_embeds"].shape[1]) if kw.get("inputs_embeds") is not None else -1), with_kwargs=True)
    try:
        o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=new_tokens, do_sample=False, use_mtp=True, pad_token_id=A.EOT, eos_token_id=[A.IM_END, A.EOT])
    finally: h.remove()
    new = o[0, len(ids):].tolist(); d = REC["d"]; d["tokens|i32"] = np.array(ids, dtype=np.int32); d["generated|i32"] = np.array(new, dtype=np.int32)
    d["main_pass_widths|i32"] = np.array(passes, dtype=np.int32)
    info = dict(name=name, tokens=len(ids), new_tokens=len(new), main_passes_after_prefill=len(passes) - 1, mtp_calls=REC["call"], tokens_per_pass=len(new) / max(len(passes) - 1, 1),
                text=tok.decode(new)[:300], mtp=M.S.get("last_mtp"))
    np.savez_compressed(f"{OUT}/mtp_{name}.npz", **d); json.dump(dict(info=info, modules=REC.get("modules"), taps=REC["meta"]), open(f"{OUT}/mtp_{name}.meta.json", "w"), indent=0)
    small = {k: a for k, a in d.items() if a.nbytes <= 400_000}
    np.savez_compressed(f"{GIT}/mtp_{name}.extrait.npz", **small); json.dump(dict(info=info, modules=REC.get("modules")), open(f"{GIT}/mtp_{name}.meta.json", "w"), indent=0)
    print(f"[références MTP] {name} : {len(new)} jetons en {len(passes) - 1} passes ({info['tokens_per_pass']:.2f} par passe), {REC['call']} appels du bloc MTP, {len(d)} tableaux, "
          f"complet {os.path.getsize(f'{OUT}/mtp_{name}.npz') / 1e6:.1f} Mo, extrait {os.path.getsize(f'{GIT}/mtp_{name}.extrait.npz') / 1e6:.1f} Mo", flush=True)
    return info


try:
    ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
    LP.load(model, "/workspace/work_v2/pkg_f14/coeur"); P.install(lm, *ple)
    p_agent = tok.apply_chat_template(AGENT, tools=A.CODE_TOOLS, add_generation_prompt=True, tokenize=True, reasoning_effort="off")
    infos = [run("prose96", tok.encode(PROSE)[:96], 48), run("code96", tok.encode(CODE)[:96], 48), run("agent_outils", p_agent, 96)]
    man = json.load(open(f"{OUT}/MANIFESTE.json")); man["mtp"] = dict(sequences=infos, note="bloc MTP quantifié E8 au plus proche (4 bpw visés), generate(use_mtp=True) ; un appel = une proposition",
                                                                       fichiers={f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f.startswith("mtp_") and f.endswith(".npz")})
    json.dump(man, open(f"{OUT}/MANIFESTE.json", "w"), indent=1, ensure_ascii=False); json.dump(man, open(f"{GIT}/MANIFESTE.json", "w"), indent=1, ensure_ascii=False)
finally:
    MtpModel.from_pretrained = classmethod(M.S["orig"]); Q.restore_teacher(); P.uninstall()
print(f"[références MTP] terminé en {time.time() - t0:.0f}s")
