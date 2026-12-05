# Formic V2 — sessions de CALIBRATION écrites par le professeur BF16 (pour cal_A) : outils simulés sur les réserves `cal`,
# contextes ToolACE / glaive de calibration (dérivé de jobs/002_teacher_gen.py).
import os, sys, json, time, random, hashlib, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_agent, q4_quant as Q, q4_ple as P
importlib.reload(q4_agent); Q.init(model); Q.restore_teacher(); P.uninstall()
D = "/workspace/work_v2/data"; SEED = 5151
GEN = [json.loads(l) for l in open(f"{D}/gen_contexts_cal.jsonl")]; POOL = json.load(open(f"{D}/pools.json"))
S_ = []; rng = random.Random(SEED); seen = set(); tp = []
for t in POOL["tools"]:
    if t["function"]["name"] not in seen: seen.add(t["function"]["name"]); tp.append(t)
for g in GEN:
    s = dict(part="cal", domain="agentic", subtype=g["subtype"], source_id=g["source_id"], dataset=g["dataset"], messages=list(g["messages"]), tools=g["tools"], effort=g["effort"],
             max_new=512, max_rounds=4, env=q4_agent.DatasetEnv(g["sim"]["ref"]), kind="dataset", sources=[g["source_id"]])
    if g["subtype"] == "many_tools":
        own = {t["function"]["name"] for t in g["tools"]}; extra = [t for t in rng.sample(tp, 40) if t["function"]["name"] not in own][:28]; tl = list(g["tools"]) + extra; rng.shuffle(tl); s["tools"] = tl
    S_.append(s)
r2 = random.Random(SEED + 1)
for k in range(18):
    s = q4_agent.make_code_session(r2, POOL["code"]["cal"], k, long=k < 5, effort=("off", "low", "high")[k % 3])
    s.update(part="cal", domain="agentic", subtype="sim_code_long" if k < 5 else "sim_code", dataset="codeparrot/codeparrot-clean (outils simulés)")
    s["source_id"] = "sim-code-cal/" + hashlib.sha1("|".join(s["sources"]).encode()).hexdigest()[:12]; S_.append(s)
for k in range(12):
    s = q4_agent.make_search_session(r2, POOL["wiki"]["cal"], k, effort=("high", "off", "low")[k % 3])
    s.update(part="cal", domain="agentic", subtype="sim_search", dataset="wikimedia/wikipedia:20231101.en (outils simulés)")
    s["source_id"] = "sim-search-cal/" + hashlib.sha1("|".join(s["sources"]).encode()).hexdigest()[:12]; S_.append(s)
print("sessions de calibration à générer :", len(S_)); t0 = time.time()
q4_agent.run_sessions(model, tok, S_)
tot = 0
with open(f"{D}/gen_sessions_cal.jsonl", "w") as f:
    for s in S_:
        n = len(tok.apply_chat_template(s["messages"], tools=s["tools"], add_generation_prompt=False, tokenize=True, reasoning_effort=s["effort"])); tot += n
        f.write(json.dumps(dict(part="cal", domain="agentic", subtype=s["subtype"], source_id=s["source_id"], dataset=s["dataset"], sources=s["sources"], messages=s["messages"], tools=s["tools"],
                                effort=s["effort"], rounds=s["rounds"], truncated=s["truncated"], gen_tokens=s["gen_tokens"], tokens=n), ensure_ascii=False) + "\n")
print("génération terminée en %.0fs ; %d jetons au total" % (time.time() - t0, tot))
