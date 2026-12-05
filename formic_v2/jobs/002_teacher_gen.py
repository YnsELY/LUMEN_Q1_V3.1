# Formic V2 — sessions de sélection (dev) et de confirmation (conf) écrites par le professeur BF16
# (dérivé de formic_inkling/jobs/002_teacher_gen.py ; boucle d'agent et outils simulés : lab/q4_agent.py)
import os, sys, json, time, random, hashlib, importlib
import torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_agent; importlib.reload(q4_agent)
D = "/workspace/work_v2/data"; SEED = 4242
GEN = [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]
POOL = json.load(open(f"{D}/pools.json"))
# 0. contrôle : génération par lot (remplissage à gauche) contre génération seule
ps = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True, reasoning_effort="off")
      for q in ("Name three prime numbers greater than 50.", "Écris un haïku sur l'automne, puis explique-le en une phrase très détaillée pour un enfant de dix ans.", "What is the capital of Australia? One word.")]
single = [q4_agent.generate(model, tok, [p], 48)[0] for p in ps]
batch = q4_agent.generate(model, tok, ps, 48)
same = [s[:min(len(s), len(b))] == b[:min(len(s), len(b))] for s, b in zip(single, batch)]
print("contrôle lot/seul : identiques =", same, [tok.decode(b)[:80] for b in batch])
# 1. sessions
S = []; rng = random.Random(SEED); seen = set(); tp = []
for t in POOL["tools"]:
    if t["function"]["name"] not in seen: seen.add(t["function"]["name"]); tp.append(t)
for g in GEN:
    s = dict(part=g["part"], domain=g["domain"], subtype=g["subtype"], source_id=g["source_id"], dataset=g["dataset"], messages=list(g["messages"]), tools=g["tools"],
             effort=g["effort"], max_new=min(g["max_new"], 1536), max_rounds=1, env=None, kind="dataset" if g.get("sim") else "plain", sources=[g["source_id"]])
    if g.get("sim"):
        s["env"] = q4_agent.DatasetEnv(g["sim"]["ref"]); s["max_rounds"] = 4; s["max_new"] = 512
        if g["subtype"] == "many_tools":
            own = {t["function"]["name"] for t in g["tools"]}; extra = [t for t in rng.sample(tp, 40) if t["function"]["name"] not in own][:28]
            tl = list(g["tools"]) + extra; rng.shuffle(tl); s["tools"] = tl
    S.append(s)
for part in ("dev", "conf"):
    r2 = random.Random(SEED + (1 if part == "dev" else 2))
    for k in range(10):
        s = q4_agent.make_code_session(r2, POOL["code"][part], k, long=k < 3, effort=("off", "low", "high")[k % 3])
        s.update(part=part, domain="agentic", subtype="sim_code_long" if k < 3 else "sim_code", dataset="codeparrot/codeparrot-clean (outils simulés)")
        s["source_id"] = "sim-code/" + hashlib.sha1("|".join(s["sources"]).encode()).hexdigest()[:12]; S.append(s)
    for k in range(6):
        s = q4_agent.make_search_session(r2, POOL["wiki"][part], k, effort=("high", "off", "low")[k % 3])
        s.update(part=part, domain="agentic", subtype="sim_search", dataset="wikimedia/wikipedia:20231101.en (outils simulés)")
        s["source_id"] = "sim-search/" + hashlib.sha1("|".join(s["sources"]).encode()).hexdigest()[:12]; S.append(s)
print("sessions à générer :", len(S)); t0 = time.time()
q4_agent.run_sessions(model, tok, S)
print("génération terminée en %.0fs" % (time.time() - t0))
with open(f"{D}/gen_sessions.jsonl", "w") as f:
    for s in S:
        n = len(tok.apply_chat_template(s["messages"], tools=s["tools"], add_generation_prompt=False, tokenize=True, reasoning_effort=s["effort"]))
        f.write(json.dumps(dict(part=s["part"], domain=s["domain"], subtype=s["subtype"], source_id=s["source_id"], dataset=s["dataset"], sources=s["sources"], messages=s["messages"],
                                tools=s["tools"], effort=s["effort"], rounds=s["rounds"], truncated=s["truncated"], gen_tokens=s["gen_tokens"], tokens=n), ensure_ascii=False) + "\n")
c = {}
for s in S:
    k = (s["part"], s["subtype"]); d = c.setdefault(k, [0, 0, 0, 0, 0]); d[0] += 1; d[1] += s["rounds"]; d[2] += s["gen_tokens"]; d[3] += sum(m["role"] == "tool" for m in s["messages"]); d[4] += s["truncated"] is not None
for k, v in sorted(c.items()): print(k, "sessions %d, tours %d, jetons générés %d, réponses d'outil %d, tronquées %d" % tuple(v))
ex = next(s for s in S if s["subtype"] == "sim_code")
print(tok.apply_chat_template(ex["messages"], tools=ex["tools"], add_generation_prompt=False, tokenize=False, reasoning_effort=ex["effort"])[-3500:])
