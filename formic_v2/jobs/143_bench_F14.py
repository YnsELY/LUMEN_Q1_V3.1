TAG = "F14"
# Formic V2 — BFCL v4 puis EvalPlus avec le paquet final F14 : les poids sont RELUS depuis le paquet livré (coeur.tar extrait),
# la table PLE à 4 bits est installée comme à l'évaluation. Contrôle avant génération : les 246 tâches d'appel d'outil doivent
# redonner les sorties enregistrées pour F14 (results/toolcalls_F14.json). Notation à part : jobs/142_bench_note.py.
import sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, q4_campaign as C, q4_toolcalls as TC, gguf_load as G, bench_gen as BG, bench_bfcl as BB, bench_evalplus as BE, q4_load_pkg as LP
for m in (BG, BB, BE, LP): importlib.reload(m)
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
OUT = "/workspace/work_v2/bench/out"; RES = C.RES; t0 = time.time()
try:
    ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
    load = LP.load(model, "/workspace/work_v2/pkg_f14/coeur"); P.install(model.model.language_model, *ple)
    tasks = [json.loads(l) for l in open("/workspace/work_v2/data/toolcall_tasks.jsonl")]; ref = json.load(open(f"{RES}/toolcalls_F14.json"))["results"]
    res = TC.run(model, tok, tasks); same = sum(r["calls"] == q["calls"] and r["complete"] == q["complete"] for r, q in zip(res, ref))
    sc = TC.score(res, tasks); print(f"[{TAG}] contrôle du chargement : {same}/{len(tasks)} sorties identiques à celles enregistrées pour F14 ; valide={sc['valide']:.4f} ; {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(load=load, ple=list(ple), toolcalls_same=same, toolcalls_n=len(tasks), toolcalls_valide=sc["valide"]), open(f"{RES}/bench_chargement_F14.json", "w"), indent=1)
    assert same >= 0.95 * len(tasks), "le modèle chargé ne reproduit pas F14"
    info = BG.generate(model, tok, BB.items(tok), f"{OUT}/bfcl_{TAG}.jsonl", nocall_cutoff=BB.NOCALL)
    print(f"[bfcl {TAG}] {info['n']} invites, {info['batches']} lots, {info['seconds']:.0f}s", flush=True)
    info = BG.generate(model, tok, BE.items(tok), f"{OUT}/evalplus_{TAG}.jsonl", stop_text="\n```")
    sol, st = BE.solutions(tok, f"{OUT}/evalplus_{TAG}.jsonl")
    print(f"[evalplus {TAG}] {info['n']} invites, {info['batches']} lots, {info['seconds']:.0f}s ; {st}", flush=True)
finally:
    Q.restore_teacher(); P.uninstall()
print(f"[{TAG}] terminé en {time.time() - t0:.0f}s")
