"""Formic V2 — adaptateur EvalPlus (HumanEval+ v0.1.10 et MBPP+ v0.2.0, paquet evalplus 0.3.1). Nouveau fichier (5 décembre 2026).
Invite : celle d'EvalPlus pour les modèles de conversation (consigne + problème dans un bloc de code, puis début de réponse imposé
« Below is a Python script… ```python »), rendue par le gabarit officiel de Qwen4, réflexion désactivée. Génération gloutonne,
512 jetons au plus (EvalPlus : 768 par défaut), arrêt à la fermeture du bloc de code. La notation (extraction et exécution des tests) est faite par EvalPlus
lui-même, dans un processus à part sans droits (voir jobs/142_bench_note.py)."""
import json
PROMPTS = "/workspace/work_v2/bench/evalplus_prompts.json"


def items(tok):
    out = []
    for x in json.load(open(PROMPTS)):
        ids = tok.apply_chat_template([{"role": "user", "content": x["user"]}], add_generation_prompt=True, tokenize=True, reasoning_effort="off") + tok.encode(x["prefill"])
        out.append(dict(id=x["id"], dataset=x["dataset"], prompt=ids, max_new=512))
    return out


def solutions(tok, path):
    """Fichier de sorties -> {dataset: [dict(task_id, solution)]} ; la solution est le code généré jusqu'à la fermeture du bloc."""
    import q4_agent as A
    ds = {x["id"]: x["dataset"] for x in json.load(open(PROMPTS))}; out = {"humaneval": [], "mbpp": []}; stats = dict(n=0, closed=0, truncated=0)
    for l in open(path):
        r = json.loads(l); new = r["new"]
        for stop in (A.IM_END, A.EOT):
            if stop in new: new = new[:new.index(stop)]
        s = tok.decode(new); closed = "\n```" in s
        if closed: s = s[:s.index("\n```")]
        stats["n"] += 1; stats["closed"] += closed; stats["truncated"] += (not closed and len(new) >= 512)
        out[ds[r["id"]]].append(dict(task_id=r["id"], solution=s))
    return out, stats
