"""Formic V2 — vérification de comportement sur des appels d'outil (mandat § 2 bis point 5). Nouveau fichier.
Pour chaque tâche (premier message de l'utilisateur + outils déclarés), génération gloutonne du tour de l'assistant, puis :
  * `parse`   : le tour est terminé (<|im_end|>) et contient au moins un appel au balisage correct (analyse de q4_agent.parse_new,
                même grammaire que encoding_qwen4.parse_assistant_response_ids) ;
  * `outil`   : les fonctions appelées sont exactement les fonctions attendues (multi-ensemble) et toutes sont déclarées ;
  * `valide`  : `outil` et, pour chaque appel attendu, un appel généré de même nom aux arguments égaux (valeurs JSON comparées
                après conversion ; entiers et flottants égaux confondus) ;
  * `comme_bf16` : mêmes appels (noms et arguments textuels) que le professeur BF16 sur la même tâche.
Ce ne sont pas des pourcentages de capacité : c'est un contrôle que la KL ne cache pas une régression de format."""
import json, time
import q4_agent


def _norm(v):
    if isinstance(v, str):
        s = v.strip()
        try: return _norm(json.loads(s))
        except Exception: return s
    if isinstance(v, bool) or v is None: return v
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, list): return [_norm(x) for x in v]
    if isinstance(v, dict): return {str(k): _norm(x) for k, x in sorted(v.items())}
    return str(v)


def run(model, tok, tasks, max_new=384, log=None):
    prompts = [tok.apply_chat_template(t["messages"], tools=t["tools"], add_generation_prompt=True, tokenize=True, reasoning_effort=t["effort"]) for t in tasks]
    t0 = time.time(); outs = q4_agent.generate(model, tok, prompts, max_new, log=log); res = []
    for t, new in zip(tasks, outs):
        r = q4_agent.parse_new(tok, new, t["effort"] == "off")
        res.append(dict(source_id=t["source_id"], complete=r["complete"], calls=[[n, a] for n, a in r["calls"]], content=r["content"][:400], n_new=len(new)))
    if log: log("  %d tâches en %.0fs" % (len(tasks), time.time() - t0))
    return res


def score(res, tasks, ref=None):
    n = len(tasks); c = dict(parse=0, outil=0, valide=0, comme_bf16=0)
    for k, (r, t) in enumerate(zip(res, tasks)):
        declared = {x["function"]["name"] for x in t["tools"]}
        ok = r["complete"] and len(r["calls"]) > 0; c["parse"] += ok
        gn = sorted(x[0] for x in r["calls"]); en = sorted(e["name"] for e in t["expected"])
        tool_ok = ok and gn == en and all(x in declared for x in gn); c["outil"] += tool_ok
        if tool_ok:
            gen = [(x[0], _norm(x[1])) for x in r["calls"]]; good = True
            for e in t["expected"]:
                tgt = (e["name"], _norm(e["arguments"]))
                if tgt in gen: gen.remove(tgt)
                else: good = False; break
            c["valide"] += good
        if ref is not None: c["comme_bf16"] += (r["calls"] == ref[k]["calls"] and r["complete"] == ref[k]["complete"])
    out = dict(n=n, **{k: v / n for k, v in c.items()}, counts=c)
    if ref is None: out.pop("comme_bf16"); out["counts"].pop("comme_bf16")
    return out
