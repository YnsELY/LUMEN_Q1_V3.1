"""Formic V2 — calibration agentique enrichie `cal_A` (levier du mandat § 2 bis : part agentique plus forte, réponses d'outil longues
et variées, déclarations d'outils, messages système, sessions longues, traces générées par le BF16).
Dérivé de build_data_v2.py (lui-même de formic_inkling/data/build_data_ink.py) ; idée de formic_inkling/PLAN_AMELIORATION_AGENTIQUE.md (A1).

cal_A = documents de cal_w conservés (toutes les conversations ; code, prose, multilingue, math, web réduits au prorata)
        + documents agentiques nouveaux : trajectoires réelles OpenHands et SWE-smith (plages de calibration),
          sessions écrites par le professeur avec outils simulés (réserves `cal`) et contextes ToolACE / glaive de calibration.
Les sessions longues sont découpées en morceaux consécutifs de 2048 jetons (4 au plus par session).
Chaque jeton reçoit son étiquette de segment (pour les variantes de pondération du Gram).
Étapes : `exist` (CPU, réseau) -> cal_A_exist.pt ; `final` (après la génération du professeur) -> cal_A.pt, cal_A_lab.pt, cal_A_meta.json
"""
import os, sys, json, random
os.environ["CUDA_VISIBLE_DEVICES"] = ""
stage = sys.argv[1] if len(sys.argv) > 1 else "exist"
sys.argv = [sys.argv[0], "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import build_data_v2 as B
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_model
D = B.D; L = 2048; tok = B.tok; eq = q4_model.encoder_module(); enc = eq.Qwen4ChatEncoder(tok)
SEG = ["raw", "model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]; SID = {s: i for i, s in enumerate(SEG)}
def seg_class(tag, allow_special):
    if tag.endswith("/role") or tag == "gen": return "special"
    if tag.startswith("sys/"): return "system"
    if tag.startswith("tools/"): return "tools_decl"
    if tag.startswith("user/"): return "user"
    if tag.startswith("tool/"): return "tool_response"
    if tag.startswith("asst/think"): return "special" if allow_special else "model_thinking"
    if tag.startswith("asst/content"): return "model_text"
    if tag.startswith("tc/"): return "model_tool_call"
    raise ValueError(tag)
def label_conv(msgs, tools, effort):
    ids, lab = [], []
    for s in enc.encode(msgs, tools=tools, add_generation_prompt=False, reasoning_effort=effort):
        if not s.text: continue
        c = SID[seg_class(s.tag, s.allow_special)]
        for x in tok.tokenize_segment(s.text, allow_special=s.allow_special): ids.append(x); lab.append(SID["special"] if x >= 248044 else c)
    return ids, lab

def chunks(ids, lab, sid, maxc=4):
    out = []
    for c in range(min(maxc, len(ids) // L)): out.append((sid + f"#{c}", ids[c * L:(c + 1) * L], lab[c * L:(c + 1) * L]))
    return out

def ev_filter():
    RAW = [json.loads(l) for l in open(f"{D}/raw_windows.jsonl")]; EX = [json.loads(l) for l in open(f"{D}/conv_existing.jsonl")]; GN = [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]
    for r in RAW: B.EV_G.update(B.grams(tok.decode(r["ids"]))); B.EV_IDS.add(r["source_id"])
    for r in EX + GN:
        B.EV_IDS.add(r["source_id"]); B.EV_G.update(B.grams(B._msgtext(r["messages"])))
        if r.get("sim") and r["sim"].get("ref"): B.EV_G.update(B.grams(B._msgtext(r["sim"]["ref"])))

def repo_of(key, iid): return iid.rsplit("-", 1)[0] if key == "openhands" else iid.split(".")[0]

if stage == "exist":
    ev_filter(); docs = []; rep = {}
    # Trajectoires d'agents : (1) aucun dépôt de code commun avec dev/conf ; (2) le filtre de 13 mots ignore l'échafaudage commun
    # (invites système, consignes, en-têtes de sorties d'outil) = 13-grammes présents dans au moins 3 trajectoires dev/conf.
    EX = [json.loads(l) for l in open(f"{D}/conv_existing.jsonl")]; cnt = {}
    for r in EX:
        if r["subtype"].startswith(("openhands", "swesmith")):
            for g in B.grams(B._msgtext(r["messages"])): cnt[g] = cnt.get(g, 0) + 1
    B.BOILER.update(g for g, c in cnt.items() if c >= 3)
    ev_repos = {}
    for name, split, key in (("SWE-Gym/OpenHands-Sampled-Trajectories", "train.raw", "openhands"), ("SWE-bench/SWE-smith-trajectories", "tool", "swesmith")):
        ev_repos[key] = set()
        for j, r in enumerate(B.stream(name, split=split)):
            if j >= 300: break
            ev_repos[key].add(repo_of(key, r["instance_id"]))
    allrep = ev_repos["openhands"] | ev_repos["swesmith"]; rep["eval_repos"] = sorted(allrep); rep["boiler_13grams"] = len(B.BOILER)
    B.log("dépôts de dev/conf exclus de la calibration :", len(allrep), "; 13-grammes d'échafaudage :", len(B.BOILER))
    for name, split, conv, key, want in (("SWE-Gym/OpenHands-Sampled-Trajectories", "train.raw", B.openhands_conv, "openhands", 44), ("SWE-bench/SWE-smith-trajectories", "tool", B.swesmith_conv, "swesmith", 44)):
        lo, hi = B.RANGES[key]["cal"]; got = 0; ns = 0; nclash = 0
        for j, r in enumerate(B.stream(name, split=split)):
            if j < lo: continue
            if j >= hi or got >= want: break
            if j % 3: continue                       # dépôts variés
            if repo_of(key, r["instance_id"]) in allrep: continue
            try:
                msgs, tools = conv(r); sid = f"{key}/{j}"
                if B.clash(sid, B._msgtext(msgs)[:60000]): nclash += 1; continue
                ids, lab = label_conv(msgs, tools, B.eff(j))
            except Exception: continue
            if len(ids) < L: continue
            cs = chunks(ids, lab, sid, maxc=3)[:want - got]
            docs += [(c[0], c[1], c[2], name) for c in cs]; got += len(cs); ns += 1
        rep[key] = dict(docs=got, sessions=ns, rejected_13gram=nclash); B.log("cal_A", key, rep[key])
    torch.save(docs, f"{D}/cal_A_exist.pt"); json.dump(rep, open(f"{D}/cal_A_exist.json", "w"))

if stage == "final":
    X = torch.load(f"{D}/cal_w.pt"); meta = json.load(open(f"{D}/cal_w_meta.json"))
    keep_n = dict(chat=224, code=77, prose=58, multi=58, math=38, web=25); cnt = {k: 0 for k in keep_n}; base = []
    for i, d in enumerate(meta["docs"]):
        if cnt[d["domain"]] < keep_n[d["domain"]]: cnt[d["domain"]] += 1; base.append((d["domain"], d["source_id"], X[i].tolist(), None, d["dataset"]))
    new = [("agentic_exist", sid, ids, lab, ds) for sid, ids, lab, ds in torch.load(f"{D}/cal_A_exist.pt")]
    gen = [json.loads(l) for l in open(f"{D}/gen_sessions_cal.jsonl")]
    rng = random.Random(B.SEED + 3); rng.shuffle(gen); cur_i, cur_l, srcs = [], [], []; ngen = 0
    for s in gen:
        try: ids, lab = label_conv(s["messages"], s["tools"], s["effort"])
        except Exception: continue
        if len(ids) >= L:
            for c in chunks(ids, lab, s["source_id"], maxc=4): new.append(("agentic_gen", c[0], c[1], c[2], s["dataset"])); ngen += 1
        else:
            cur_i += ids; cur_l += lab; srcs.append(s["source_id"])
            if len(cur_i) >= L: new.append(("agentic_gen", "|".join(srcs[:4]), cur_i[:L], cur_l[:L], "sessions courtes du professeur (paquet)")); ngen += 1; cur_i, cur_l, srcs = [], [], []
    tot = len(base) + len(new)
    # entrelacement : les documents nouveaux répartis régulièrement
    order = []; bi = ni = 0
    for t in range(tot):
        if ni < len(new) and (bi >= len(base) or (ni + 0.5) / len(new) <= (bi + 0.5) / len(base)): order.append(new[ni]); ni += 1
        else: order.append(base[bi]); bi += 1
    XA = torch.tensor([o[2] for o in order], dtype=torch.int32)
    LA = torch.tensor([o[3] if o[3] is not None else [0] * L for o in order], dtype=torch.uint8)
    known = torch.tensor([o[3] is not None for o in order])
    torch.save(XA, f"{D}/cal_A.pt"); torch.save(dict(lab=LA, known=known), f"{D}/cal_A_lab.pt")
    comp = {}
    for o in order: comp[o[0]] = comp.get(o[0], 0) + 1
    seg = {SEG[i]: int((LA[known] == i).sum()) for i in range(len(SEG))}
    json.dump(dict(n_docs=tot, tokens=int(XA.numel()), composition=comp, segments_in_labelled_docs=seg, labelled_docs=int(known.sum()),
                   docs=[dict(domain=o[0], source_id=o[1], dataset=o[4]) for o in order]), open(f"{D}/cal_A_meta.json", "w"), ensure_ascii=False, indent=0)
    print("cal_A", tuple(XA.shape), comp, "segments", seg)
