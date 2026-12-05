"""Formic V2 — calibration `cal_C` = `cal_B` + des trajectoires réelles SWE-smith supplémentaires (dépôts de calibration, sessions non
encore utilisées). Dérivé de rebuild_traj_v2.py. But : tester si davantage de trajectoires réelles d'agents de code améliore encore la
KL agentique (V2-cal en apportait 59 documents). Sorties : cal_C.pt, cal_C_lab.pt, cal_C_meta.json"""
import os, sys, json, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.argv = [sys.argv[0], "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import build_data_v2 as B
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_cal_agentic_v2.py")).read().split('def repo_of')[0]
ns = {"__file__": __file__, "__name__": "calA"}; exec(compile(src.replace('stage = sys.argv[1] if len(sys.argv) > 1 else "exist"', 'stage = "none"'), "calA", "exec"), ns)
label_conv, chunks = ns["label_conv"], ns["chunks"]
D = B.D; L = 2048; WANT = int(os.environ.get("EXTRA_DOCS", 160))
def repo_of(iid): return iid.split(".")[0]
def part_of(repo): return ("dev", "conf", "cal", "cal")[int(hashlib.sha1(repo.encode()).hexdigest(), 16) % 4]
mB = json.load(open(f"{D}/cal_B_meta.json")); used = {d["source_id"].split("#")[0] for d in mB["docs"] if d["source_id"].startswith("swesmith/")}
for r in [json.loads(l) for l in open(f"{D}/raw_windows.jsonl")]: B.EV_G.update(B.grams(B.tok.decode(r["ids"]))); B.EV_IDS.add(r["source_id"])
cnt = {}
for r in [json.loads(l) for l in open(f"{D}/conv_existing.jsonl")] + [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]:
    B.EV_IDS.add(r["source_id"]); g = B.grams(B._msgtext(r["messages"])); B.EV_G.update(g)
    if r.get("sim") and r["sim"].get("ref"): B.EV_G.update(B.grams(B._msgtext(r["sim"]["ref"])))
    if r["subtype"].startswith(("openhands", "swesmith")):
        for x in g: cnt[x] = cnt.get(x, 0) + 1
B.BOILER.update(x for x, c in cnt.items() if c >= 3)
cand = []; per_repo = {}
for j, r in enumerate(B.stream("SWE-bench/SWE-smith-trajectories", split="tool")):
    if j >= 6000: break
    repo = repo_of(r["instance_id"])
    if part_of(repo) != "cal" or f"swesmith/{j}" in used or per_repo.get(repo, 0) >= 6: continue
    try: msgs, tools = B.swesmith_conv(r)
    except Exception: continue
    cand.append((j, repo, msgs, tools, B.grams(B._msgtext(msgs)[:80000]))); per_repo[repo] = per_repo.get(repo, 0) + 1
    if len(cand) >= 500: break
rc = {}
for j, repo, msgs, tools, g in cand:
    for x in g: rc.setdefault(x, set()).add(repo)
scaf = {x for x, v in rc.items() if len(v) >= 4}; del rc
docs = []; ncl = 0; ns_ = 0
for j, repo, msgs, tools, g in cand:
    if len(docs) >= WANT: break
    if (g & B.EV_G) - B.BOILER - scaf: ncl += 1; continue
    try: ids, lab = label_conv(msgs, tools, B.eff(j))
    except Exception: continue
    if len(ids) < L: continue
    cs = chunks(ids, lab, f"swesmith/{j}", maxc=3)[:WANT - len(docs)]; docs += cs; ns_ += 1
XB = torch.load(f"{D}/cal_B.pt"); LB = torch.load(f"{D}/cal_B_lab.pt")
X = torch.cat([XB, torch.tensor([d[1] for d in docs], dtype=torch.int32)]); lab = torch.cat([LB["lab"], torch.tensor([d[2] for d in docs], dtype=torch.uint8)]); known = torch.cat([LB["known"], torch.ones(len(docs), dtype=torch.bool)])
torch.save(X, f"{D}/cal_C.pt"); torch.save(dict(lab=lab, known=known), f"{D}/cal_C_lab.pt")
comp = dict(mB["composition"]); comp["agentic_exist"] = comp.get("agentic_exist", 0) + len(docs)
json.dump(dict(n_docs=int(X.shape[0]), tokens=int(X.numel()), composition=comp, extra=dict(docs=len(docs), sessions=ns_, repos=len({c[1] for c in cand}), rejected_13gram=ncl, candidates=len(cand)),
               docs=mB["docs"] + [dict(domain="agentic_exist", source_id=d[0], dataset="SWE-bench/SWE-smith-trajectories") for d in docs]), open(f"{D}/cal_C_meta.json", "w"), ensure_ascii=False, indent=0)
print("cal_C", tuple(X.shape), comp, "; ajout :", len(docs), "documents,", ns_, "sessions, rejet 13 mots", ncl, "sur", len(cand))
