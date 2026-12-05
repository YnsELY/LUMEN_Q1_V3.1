TAG = "BF16"
# Formic V2 — BFCL v4 (catégories à un tour), génération du professeur BF16. Notation à part : jobs/142_bench_note.py.
import sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, q4_agent as A, gguf_load as G, bench_gen as BG, bench_bfcl as BB
for m in (BG, BB): importlib.reload(m)
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
OUT = "/workspace/work_v2/bench/out"; items = BB.items(tok); t0 = time.time()
pil = [x for x in items if x["cat"] == "simple_python"][:32]
import os
if os.path.exists(f"{OUT}/bfcl_pilote_{TAG}.jsonl"): os.remove(f"{OUT}/bfcl_pilote_{TAG}.jsonl")
BG.generate(model, tok, pil, f"{OUT}/bfcl_pilote_{TAG}.jsonl", nocall_cutoff=BB.NOCALL)
for l in list(open(f"{OUT}/bfcl_pilote_{TAG}.jsonl"))[:3]:
    r = A.parse_new(tok, json.loads(l)["new"], True); print("[pilote]", json.loads(l)["id"], r["complete"], r["calls"], repr(r["content"][:120]), flush=True)
info = BG.generate(model, tok, items, f"{OUT}/bfcl_{TAG}.jsonl", nocall_cutoff=BB.NOCALL)
print(f"[bfcl {TAG}] {info['n']} invites, {info['batches']} lots, {info['seconds']:.0f}s", flush=True)
