TAG = "BF16"
# Formic V2 — EvalPlus (HumanEval+ et MBPP+), génération du professeur BF16. Notation à part : jobs/142_bench_note.py.
import sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, gguf_load as G, bench_gen as BG, bench_evalplus as BE
for m in (BG, BE): importlib.reload(m)
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
OUT = "/workspace/work_v2/bench/out"; items = BE.items(tok)
info = BG.generate(model, tok, items, f"{OUT}/evalplus_{TAG}.jsonl", stop_text="\n```")
sol, st = BE.solutions(tok, f"{OUT}/evalplus_{TAG}.jsonl")
print(f"[evalplus {TAG}] {info['n']} invites, {info['batches']} lots, {info['seconds']:.0f}s ; {st}", flush=True)
