TAG = "F14"
# Formic V2 — sorties de référence pour le portage du moteur (runtime Formic) : graphe PyTorch de Transformers 5.26.0, poids du
# paquet final F14 RELUS depuis coeur.tar, table PLE à 4 bits. Pour chaque séquence fixe : jetons, états à l'entrée de chaque couche
# (4 flux, 8192), sorties des routeurs, détail de cinq couches (entrée et sortie de chaque module feuille), logits (64 meilleurs par
# position, lignes complètes pour les dernières positions), puis décodage glouton avec cache (jetons et 64 meilleurs logits par pas).
# Ces fichiers servent à vérifier un moteur couche par couche sur une machine qui ne peut pas charger le graphe PyTorch (70 Go).
# Les activations sont en BF16 (type du graphe) : elles sont écrites telles quelles en uint16 (clé « …|bf16 ») ; le reste en float32
# ou en entiers. Sortie : /workspace/export/formic_v2_references_moteur/ (complet) et results/moteur_refs/ (extrait pour le dépôt).
import os, sys, json, time, importlib, hashlib
import numpy as np, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, q4_campaign as C, q4_agent as A, gguf_load as G, q4_load_pkg as LP
importlib.reload(LP)
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
OUT = "/workspace/export/formic_v2_references_moteur"; GIT = "/workspace/LUMEN_Q1_V3.1/formic_v2/results/moteur_refs"; RES = C.RES
os.makedirs(OUT, exist_ok=True); os.makedirs(GIT, exist_ok=True)
lm = model.model.language_model; DETAIL = (0, 1, 3, 38, 39); t0 = time.time()

PROSE = ("La rivière descendait lentement vers la plaine, entre des rangées de peupliers que le vent d'automne dépouillait feuille après "
         "feuille. Au village, on réparait les toits avant l'hiver ; le forgeron avait rallumé son feu dès l'aube, et l'on entendait son "
         "marteau jusqu'au pont. The old bridge had been built by the monks three centuries earlier, and nobody remembered a flood high "
         "enough to reach its keystone. Every spring the children measured the water against the same mossy mark, wrote the number in a "
         "school notebook, and argued about whether the river was growing or the stones were sinking.")
CODE = ('import heapq\n\n\ndef dijkstra(graph, source):\n    """Shortest distances from source in a weighted graph given as {node: [(neighbor, weight), ...]}."""\n'
        '    dist = {source: 0.0}\n    heap = [(0.0, source)]\n    while heap:\n        d, u = heapq.heappop(heap)\n        if d > dist.get(u, float("inf")):\n            continue\n'
        '        for v, w in graph.get(u, ()):\n            nd = d + w\n            if nd < dist.get(v, float("inf")):\n                dist[v] = nd\n                heapq.heappush(heap, (nd, v))\n    return dist\n\n\n'
        'def reconstruct(prev, target):\n    path = []\n    while target is not None:\n        path.append(target)\n        target = prev.get(target)\n    return path[::-1]\n')
AGENT = [{"role": "system", "content": A.CODE_SYS},
         {"role": "user", "content": "The test tests/test_parser.py::test_empty_input fails with an IndexError. Find where the parser indexes into an empty list and tell me which file and line."}]


def bf16(t):
    t = t.detach()
    if t.dtype == torch.bfloat16: return "bf16", t.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
    if t.dtype in (torch.float32, torch.float16, torch.float64): return "f32", t.float().cpu().numpy()
    if t.dtype == torch.bool: return "u8", t.to(torch.uint8).cpu().numpy()
    return "i64", t.cpu().numpy().astype(np.int64)


class Taps:
    """Crochets : entrée de chaque couche, sortie de la dernière, routeurs de toutes les couches, feuilles des couches détaillées."""
    def __init__(self, T, sel, full=()):
        self.T = T; self.sel = sel; self.d = {}; self.h = []; self.meta = {}; self.full = tuple(full)      # full : préfixes de noms gardés à toutes les positions
    def put(self, name, t):
        if not torch.is_tensor(t) or t.numel() == 0: return
        shape0 = tuple(t.shape); x = t
        if any(name.startswith(f) for f in self.full):
            x = x[0] if (x.dim() >= 2 and x.shape[0] == 1) else x
            if x.numel() > 40_000_000: self.meta[name] = dict(shape=list(shape0), skipped="trop gros"); return
            kind, a = bf16(x); k = name; n = 1
            while f"{k}|{kind}" in self.d: n += 1; k = f"{name}#{n}"
            self.d[f"{k}|{kind}"] = a; self.meta[k] = dict(shape_full=list(shape0), shape_saved=list(a.shape), dtype=kind, toutes_positions=True); return
        if x.dim() >= 2 and x.shape[0] == 1 and x.shape[1] == self.T: x = x[0, self.sel]                    # [1, T, …] -> positions retenues
        elif x.dim() >= 1 and x.shape[0] == self.T: x = x[self.sel]                                             # [T, …]
        elif x.dim() >= 3 and x.shape[-1] == self.T and x.shape[-2] == self.T: x = x[..., self.sel, :]          # [..., T, T] -> lignes retenues
        elif x.dim() == 3 and x.shape[0] == 1 and x.shape[2] == self.T: x = x[0][:, self.sel]                   # [1, C, T] (convolutions)
        if x.numel() > 6_000_000: self.meta[name] = dict(shape=list(shape0), skipped="trop gros"); return
        kind, a = bf16(x); k = name
        n = 1
        while f"{k}|{kind}" in self.d: n += 1; k = f"{name}#{n}"                                                 # module appelé plusieurs fois
        self.d[f"{k}|{kind}"] = a; self.meta[k] = dict(shape_full=list(shape0), shape_saved=list(a.shape), dtype=kind)
    def add(self, mod, name, inputs=True):
        def pre(m, args, kwargs):
            x = args[0] if args else kwargs.get("hidden_states", kwargs.get("input"))
            if torch.is_tensor(x): self.put(name + "|in", x)
        def post(m, args, kwargs, out):
            if torch.is_tensor(out): self.put(name + "|out", out)
            elif isinstance(out, (tuple, list)):
                for i, o in enumerate(out):
                    if torch.is_tensor(o): self.put(f"{name}|out{i}", o)
        if inputs: self.h.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
        self.h.append(mod.register_forward_hook(post, with_kwargs=True))
    def install(self, detail=True, qsa_full=()):
        for i in qsa_full:                                   # contexte long : attention QSA et indexeur de ces couches, toutes positions
            L = lm.layers[i]
            self.add(L.self_attn, f"layers.{i}.self_attn", inputs=True)
            for n, m in L.self_attn.indexer.named_modules():
                self.add(m, f"layers.{i}.self_attn.indexer" + ("." + n if n else ""), inputs=True)
        for i, L in enumerate(lm.layers):
            def pre(m, args, kwargs, i=i):
                x = args[0] if args else kwargs["hidden_states"]; self.put(f"layers.{i}|in", x)
            self.h.append(L.register_forward_pre_hook(pre, with_kwargs=True))
            self.add(L.mlp.gate, f"layers.{i}.mlp.gate", inputs=False)
            if detail and i in DETAIL:
                for n, m in L.named_modules():
                    if not n or n == "mlp.gate": continue
                    leaf = len(list(m.children())) == 0
                    if type(m).__name__ in ("SiLUActivation",): continue
                    if "ngram_embedding" in n: self.add(m, f"layers.{i}.{n}", inputs=True); continue           # indices des lignes PLE lues
                    self.add(m, f"layers.{i}.{n}", inputs=leaf or n.count(".") == 0)
        def last(m, args, kwargs, out): self.put("layers.39|out", out if torch.is_tensor(out) else out[0])
        self.h.append(lm.layers[-1].register_forward_hook(last, with_kwargs=True))
        self.add(lm.embed_tokens, "embed_tokens", inputs=False)
        for n, m in lm.hyper_connection_mixer.named_modules():
            self.add(m, "hyper_connection_mixer" + ("." + n if n else ""), inputs=True)
        self.add(model.lm_head, "lm_head", inputs=True)
    def remove(self):
        for h in self.h: h.remove()
        self.h = []


def topk(logits, k=64):
    v, i = torch.topk(logits.float(), k, dim=-1); return v.cpu().numpy().astype(np.float32), i.cpu().numpy().astype(np.int32)


@torch.no_grad()
def run(name, ids, sel, detail, new_tokens, full_rows=4, qsa_full=()):
    T = len(ids); x = torch.tensor([ids], device="cuda"); tp = Taps(T, sel, full=[f"layers.{i}.self_attn" for i in qsa_full]); tp.install(detail=detail, qsa_full=qsa_full); t = time.time()
    try: out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    finally: tp.remove()
    lg = out.logits[0]; d = tp.d; v, i = topk(lg[sel]); d["logits.top64.values|f32"] = v; d["logits.top64.ids|i32"] = i
    d["logits.logsumexp|f32"] = torch.logsumexp(lg[sel].float(), -1).cpu().numpy().astype(np.float32)      # log-partition : KL exacte sur le support des 64 meilleurs
    full = {}
    kf, ff = bf16(lg[sel] if T <= 128 else lg[-16:]); full[f"logits.full|{kf}"] = ff                          # lignes complètes (jeu complet seulement)
    kd, fl = bf16(lg[-full_rows:]); d[f"logits.full_last|{kd}"] = fl; d["tokens|i32"] = np.array(ids, dtype=np.int32)
    pos = np.arange(T)[sel]; d["positions|i32"] = pos.astype(np.int32); d["argmax|i32"] = lg.float().argmax(-1).cpu().numpy().astype(np.int32)
    info = dict(name=name, tokens=T, positions_saved=[int(pos[0]), int(pos[-1])], detail_layers=list(DETAIL) if detail else [], taps=len(tp.meta), prefill_seconds=time.time() - t)
    if new_tokens:
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=new_tokens, do_sample=False, pad_token_id=A.EOT, eos_token_id=[A.IM_END, A.EOT],
                           output_logits=True, return_dict_in_generate=True)
        new = g.sequences[0, T:].tolist(); sl = torch.cat([s[:1] for s in g.logits], 0); v, i = topk(sl)
        d["decode.tokens|i32"] = np.array(new, dtype=np.int32); d["decode.top64.values|f32"] = v; d["decode.top64.ids|i32"] = i
        d["decode.logsumexp|f32"] = torch.logsumexp(sl.float(), -1).cpu().numpy().astype(np.float32)
        kf, ff = bf16(sl); full[f"decode.logits.full|{kf}"] = ff
        kd, fl = bf16(sl[:2]); d[f"decode.full_first|{kd}"] = fl
        # même suite repassée d'un bloc (sans cache) : écart numérique cache / bloc dans le graphe de référence lui-même
        y = g.sequences[:, :-1] if len(new) else x
        o2 = model(input_ids=y, attention_mask=torch.ones_like(y), use_cache=False).logits[0, T - 1:].float(); a2 = o2.argmax(-1).tolist()
        info.update(decode_tokens=len(new), decode_text=tok.decode(new)[:400], bloc_argmax_egal_cache=int(sum(int(p == q) for p, q in zip(a2, new))),
                    bloc_vs_cache_max_abs=float((o2[:len(new)] - sl.float()[:len(a2)]).abs().max()))
    np.savez(f"{OUT}/{name}.npz", **d, **full); json.dump(dict(info=info, taps=tp.meta), open(f"{OUT}/{name}.meta.json", "w"), indent=0)
    # extrait pour le dépôt : jetons, logits, décodage, états d'entrée des couches (16 dernières positions retenues), routeurs
    keep = {k: a for k, a in d.items() if k.split("|")[0].startswith(("logits.", "tokens", "positions", "argmax", "decode.")) and "full" not in k}
    for k, a in d.items():
        base = k.split("|")[0]
        if (base.startswith("layers.") and base.count(".") == 1) or base.endswith("mlp.gate") or base in ("hyper_connection_mixer", "embed_tokens", "lm_head"):
            if base.startswith("layers.") and base.count(".") == 1 and name == "code96": continue          # états des couches : trois séquences suffisent dans le dépôt
            keep[k] = a[-16:] if a.shape[0] > 16 else a
    np.savez_compressed(f"{GIT}/{name}.extrait.npz", **keep); json.dump(dict(info=info, taps={k: v for k, v in tp.meta.items() if any(q.startswith(k + "|") for q in keep)}), open(f"{GIT}/{name}.meta.json", "w"), indent=0)
    info["bytes_complet"] = os.path.getsize(f"{OUT}/{name}.npz"); info["bytes_extrait"] = os.path.getsize(f"{GIT}/{name}.extrait.npz")
    print(f"[références] {name} : {T} jetons, {len(tp.meta)} prises, complet {info['bytes_complet'] / 1e6:.1f} Mo, extrait {info['bytes_extrait'] / 1e6:.1f} Mo ; " +
          (f"décodage {info.get('decode_tokens')} jetons, bloc = cache sur {info.get('bloc_argmax_egal_cache')} ; écart max {info.get('bloc_vs_cache_max_abs'):.3f} ; " if new_tokens else "") + f"{time.time() - t:.0f}s", flush=True)
    return info


try:
    ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
    load = LP.load(model, "/workspace/work_v2/pkg_f14/coeur"); P.install(lm, *ple)
    p_prose = tok.encode(PROSE)[:96]; p_code = tok.encode(CODE)[:96]
    p_agent = tok.apply_chat_template(AGENT, tools=A.CODE_TOOLS, add_generation_prompt=True, tokenize=True, reasoning_effort="off")
    p_long = tok.encode(open("/workspace/models/qwen4-35b-a3b/README.md").read())[:2600]
    infos = []
    infos.append(run("prose96", p_prose, slice(0, 96), True, 48))
    infos.append(run("code96", p_code, slice(0, 96), True, 48))
    infos.append(run("agent_outils", p_agent, slice(len(p_agent) - 32, len(p_agent)), True, 96))
    infos.append(run("long2600", p_long, slice(len(p_long) - 16, len(p_long)), False, 16, qsa_full=(3, 39)))
    man = dict(tag=TAG, cree_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), graphe="transformers 5.26.0, Qwen4MoeForConditionalGeneration, BF16, GPU, sans noyaux du Hub",
               poids="paquet F14 relu depuis coeur.tar (lab/q4_load_pkg.py) ; table PLE E8 4 bits, pas global %r" % (ple[1],), chargement=load, sequences=infos,
               format="npz ; clé = « nom|type » ; bf16 = bits BF16 en uint16 (numpy : a.view) ; « |in » entrée, « |out » sortie du module ; « #n » = n-ième appel du module",
               fichiers={f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f.endswith(".npz")})
    json.dump(man, open(f"{OUT}/MANIFESTE.json", "w"), indent=1, ensure_ascii=False); json.dump(man, open(f"{GIT}/MANIFESTE.json", "w"), indent=1, ensure_ascii=False)
finally:
    Q.restore_teacher(); P.uninstall()
print(f"[références] terminé en {time.time() - t0:.0f}s")
