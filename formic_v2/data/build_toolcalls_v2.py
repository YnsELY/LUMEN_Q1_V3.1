"""Formic V2 — tâches d'appel d'outil pour la vérification de comportement (mandat § 2 bis point 5). Nouveau fichier ;
analyseur ToolACE repris de build_data_v2.py (lui-même de formic_inkling/data/build_data_ink.py).
Environ 240 tâches à un tour : premier message de l'utilisateur + outils déclarés ; attendu = premier(s) appel(s) de la conversation de
référence. Sources : ToolACE, lignes NON utilisées des plages dev_gen (1000-1399), conf_gen (1400-1799) et de la réserve (1800-2399) ; aucune n'est en calibration
(calibration : indices >= 2400). Sortie : /workspace/work_v2/data/toolcall_tasks.jsonl"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.argv = [sys.argv[0], "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_data_v2 as B
D = "/workspace/work_v2/data"
used = set(json.loads(l)["source_id"] for l in open(f"{D}/gen_contexts.jsonl")) | set(json.loads(l)["source_id"] for l in open(f"{D}/conv_existing.jsonl"))
out = []; n = dict(dev=0, conf=0, pool=0)
for j, r in enumerate(B.stream("Team-ACE/ToolACE", split="train")):
    if j < 1000: continue
    if j >= 2400: break
    part = "dev" if j < 1400 else "conf" if j < 1800 else "pool"; sid = f"toolace/{j}"
    if sid in used or n[part] >= (110 if part != "pool" else 60): continue
    try: msgs, tools = B.toolace_conv(r)
    except Exception: continue
    if len(msgs) < 2 or msgs[0]["role"] != "user" or not msgs[1].get("tool_calls"): continue
    exp = [dict(name=tc["function"]["name"], arguments=tc["function"]["arguments"]) for tc in msgs[1]["tool_calls"]]
    try: k = len(B.tok.apply_chat_template(msgs[:1], tools=tools, add_generation_prompt=True, tokenize=True, reasoning_effort="off"))
    except Exception: continue
    if k > 2500: continue
    out.append(dict(part=part, source_id=sid, messages=msgs[:1], tools=tools, expected=exp, effort=("off", "low")[n[part] % 2], prompt_tokens=k)); n[part] += 1
with open(f"{D}/toolcall_tasks.jsonl", "w") as f:
    for t in out: f.write(json.dumps(t, ensure_ascii=False) + "\n")
print("tâches", len(out), n, "appels attendus multiples :", sum(len(t["expected"]) > 1 for t in out))
