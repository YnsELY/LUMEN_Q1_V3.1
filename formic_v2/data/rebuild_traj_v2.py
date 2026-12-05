"""Formic V2 — trajectoires réelles d'agents de code (OpenHands, SWE-smith) : découpage PAR DÉPÔT de code.
Corrige build_data_v2.py (conv_traj) et build_cal_agentic_v2.py (étape exist) : un même dépôt revenait dans plusieurs instances, donc
dans la sélection, la confirmation et la calibration à la fois (constaté le 04/12 à 20:51 UTC, avant toute mesure).
Règle : sha1(dépôt) mod 4 -> 0 : dev, 1 : conf, 2 et 3 : calibration. Au plus 2 trajectoires par dépôt en dev/conf.
Remplace les sous-types openhands* / swesmith* de conv_existing.jsonl et écrit cal_A_exist.pt (documents de calibration étiquetés).
"""
import os, sys, json, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.argv = [sys.argv[0], "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import build_data_v2 as B
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_cal_agentic_v2.py")).read().split('def repo_of')[0]
ns = {"__file__": __file__, "__name__": "calA"}; exec(compile(src.replace('stage = sys.argv[1] if len(sys.argv) > 1 else "exist"', 'stage = "none"'), "calA", "exec"), ns)
label_conv, chunks = ns["label_conv"], ns["chunks"]
D = B.D; L = 2048
def repo_of(key, iid): return iid.rsplit("-", 1)[0] if key == "openhands" else iid.split(".")[0]
def part_of(repo): return ("dev", "conf", "cal", "cal")[int(hashlib.sha1(repo.encode()).hexdigest(), 16) % 4]
keep = [json.loads(l) for l in open(f"{D}/conv_existing.jsonl")]
keep = [r for r in keep if not r["subtype"].startswith(("openhands", "swesmith"))]
new = []; cal = []; rep = {}
for name, split, conv, key, lic, nmax in (("SWE-Gym/OpenHands-Sampled-Trajectories", "train.raw", B.openhands_conv, "openhands", "MIT (fiche du jeu)", 2400),
                                          ("SWE-bench/SWE-smith-trajectories", "tool", B.swesmith_conv, "swesmith", "MIT (fiche du jeu)", 2400)):
    got = dict(dev=0, conf=0); nlong = dict(dev=0, conf=0); per_repo = {}; calrows = []; repos = dict(dev=set(), conf=set(), cal=set())
    for j, r in enumerate(B.stream(name, split=split)):
        if j >= nmax: break
        repo = repo_of(key, r["instance_id"]); part = part_of(repo); repos[part].add(repo)
        if part == "cal":
            if len(calrows) < 400 and per_repo.get(repo, 0) < 12: calrows.append((j, r)); per_repo[repo] = per_repo.get(repo, 0) + 1
            continue
        if got[part] >= 12 or per_repo.get(repo, 0) >= 2: continue
        try: msgs, tools = conv(r)
        except Exception: continue
        want_long = nlong[part] < 3
        m = B.cut(msgs, tools, 12288 if want_long else 8192, B.eff(got[part]), min_tok=9000 if want_long else 2500)
        if m is None and want_long: m = B.cut(msgs, tools, 8192, B.eff(got[part]), min_tok=2500); want_long = False
        if m is None: continue
        if want_long: nlong[part] += 1
        new.append(dict(part=part, domain="agentic", subtype=key + ("_long" if want_long else ""), source_id=f"{key}/{j}", repo=repo, dataset=name, license=lic, messages=m, tools=tools, effort=B.eff(got[part])))
        got[part] += 1; per_repo[repo] = per_repo.get(repo, 0) + 1
    rep[key] = dict(dev_conf=got, long=nlong, repos={k: len(v) for k, v in repos.items()}, cal_candidates=len(calrows)); B.log("traj", key, rep[key])
    cal.append((key, name, conv, calrows))
with open(f"{D}/conv_existing.jsonl", "w") as f:
    for r in keep + new: f.write(json.dumps(r, ensure_ascii=False) + "\n")
# calibration : filtre de 13 mots contre dev/conf, échafaudage commun ignoré
for r in [json.loads(l) for l in open(f"{D}/raw_windows.jsonl")]: B.EV_G.update(B.grams(B.tok.decode(r["ids"]))); B.EV_IDS.add(r["source_id"])
cnt = {}
for r in keep + new + [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]:
    B.EV_IDS.add(r["source_id"]); g = B.grams(B._msgtext(r["messages"])); B.EV_G.update(g)
    if r.get("sim") and r["sim"].get("ref"): B.EV_G.update(B.grams(B._msgtext(r["sim"]["ref"])))
    if r["subtype"].startswith(("openhands", "swesmith")):
        for x in g: cnt[x] = cnt.get(x, 0) + 1
B.BOILER.update(x for x, c in cnt.items() if c >= 3)
docs = []
for key, name, conv, calrows in cal:
    got = 0; ns_ = 0; ncl = 0; want = 44
    # échafaudage propre au jeu : 13-grammes présents dans des trajectoires d'au moins 4 dépôts de calibration différents (ou de tous s'il y en a moins)
    conv_ok = []; rc = {}
    for j, r in calrows:
        try: msgs, tools = conv(r)
        except Exception: continue
        repo = repo_of(key, r["instance_id"]); g = B.grams(B._msgtext(msgs)[:80000]); conv_ok.append((j, msgs, tools, g))
        for x in g: rc.setdefault(x, set()).add(repo)
    nrep = len({repo_of(key, r["instance_id"]) for _, r in calrows}); thr = min(4, nrep)
    scaf = {x for x, v in rc.items() if len(v) >= thr}; del rc
    for j, msgs, tools, g in conv_ok:
        if got >= want: break
        try:
            sid = f"{key}/{j}"
            if sid in B.EV_IDS or ((g & B.EV_G) - B.BOILER - scaf): ncl += 1; continue
            ids, lab = label_conv(msgs, tools, B.eff(j))
        except Exception: continue
        if len(ids) < L: continue
        cs = chunks(ids, lab, sid, maxc=3)[:want - got]; docs += [(c[0], c[1], c[2], name) for c in cs]; got += len(cs); ns_ += 1
    rep[key]["cal"] = dict(docs=got, sessions=ns_, rejected_13gram=ncl, scaffold_13grams=len(scaf)); B.log("cal_A", key, rep[key]["cal"])
torch.save(docs, f"{D}/cal_A_exist.pt"); rep["boiler_13grams"] = len(B.BOILER)
json.dump(rep, open(f"{D}/traj_split.json", "w"), indent=1)
