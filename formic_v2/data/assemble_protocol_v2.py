"""Formic V2 — étape 3 des données : assemble le protocole P-Q (sélection `dev`, confirmation `conf`) à partir des fenêtres
brutes, des conversations existantes et des sessions générées par le professeur ; étiquette chaque jeton par segment
d'après les segments du codeur officiel (encoding_qwen4.Qwen4ChatEncoder) ; vérifie la disjonction des sources.
Dérivé de formic_inkling/data/build_pi2_ink.py (assemblage, hachage, scellement) et de jobs/014_diag_agentic.py (étiquettes).
Sorties : /workspace/work_v2/data/pq_{dev,conf}.pt, formic_v2/results/protocol_pq.json
"""
import os, sys, json, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_model
D = "/workspace/work_v2/data"; RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
tok = q4_model.load_tokenizer(); eq = q4_model.encoder_module(); enc = eq.Qwen4ChatEncoder(tok)
MAXW = 12288; recut = []
SEG = ["raw", "model_text", "model_thinking", "model_tool_call", "user", "tools_decl", "tool_response", "system", "special"]
SID = {s: i for i, s in enumerate(SEG)}
CTRL0 = 248044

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
    segs = enc.encode(msgs, tools=tools, add_generation_prompt=False, reasoning_effort=effort)
    ids, lab, wr = [], [], []
    for s in segs:
        if not s.text: continue
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special); c = SID[seg_class(s.tag, s.allow_special)]
        for x in t:
            ids.append(x); lab.append(SID["special"] if x >= CTRL0 else c); wr.append(1 if s.trainable else 0)
    ref = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=False, tokenize=True, reasoning_effort=effort)
    assert ids == ref, "rendu par segments différent du rendu officiel"
    return ids, lab, wr

W = {"dev": [], "conf": []}
for l in open(f"{D}/raw_windows.jsonl"):
    r = json.loads(l); n = len(r["ids"])
    W[r["part"]].append(dict(domain=r["domain"], subtype="raw", kind="raw", source_id=r["source_id"], sources=[r["source_id"]], dataset=r["dataset"], effort=None,
                             ids=r["ids"], lab=[0] * n, written=[0] * n, score_from=8192 if r["domain"] == "long" else 256))
skipped = []
for fn, kind in ((f"{D}/conv_existing.jsonl", "existing"), (f"{D}/gen_sessions.jsonl", "teacher_generated")):
    for l in open(fn):
        r = json.loads(l)
        try:
            msgs = r["messages"]; ids, lab, wr = label_conv(msgs, r["tools"], r["effort"]); cutn = 0
            while len(ids) > MAXW and len(msgs) > 3:            # plafond mémoire du pod : coupe à une frontière de message
                msgs = msgs[:-1]
                while msgs and msgs[-1]["role"] == "user": msgs = msgs[:-1]
                ids, lab, wr = label_conv(msgs, r["tools"], r["effort"]); cutn += 1
            if cutn: recut.append((r["source_id"], cutn, len(ids)))
        except Exception as e:
            skipped.append((r["source_id"], repr(e)[:120])); continue
        if len(ids) > MAXW or len(ids) < 64: skipped.append((r["source_id"], "longueur %d" % len(ids))); continue
        W[r["part"]].append(dict(domain=r["domain"], subtype=r["subtype"], kind=kind, source_id=r["source_id"], sources=r.get("sources") or [r["source_id"]], dataset=r["dataset"],
                                 effort=r["effort"], ids=ids, lab=lab, written=wr, score_from=1, truncated=r.get("truncated"), rounds=r.get("rounds")))
# disjonction dev / conf / calibration (identifiants de source)
src = {p: set(s for w in W[p] for s in w["sources"]) | set(w["source_id"] for w in W[p]) for p in W}
cal = json.load(open(f"{D}/cal_w_meta.json"))
cal_ids = set()
for d in cal["docs"]:
    for s in d["source_id"].split("|"):
        if not s.startswith("+"): cal_ids.add(s)
inter = dict(dev_conf=sorted(src["dev"] & src["conf"]), dev_cal=sorted(src["dev"] & cal_ids), conf_cal=sorted(src["conf"] & cal_ids))
assert not any(inter.values()), inter
meta = dict(protocol="P-Q", segments=SEG, skipped=skipped, disjoint=dict(dev_conf=0, dev_cal=0, conf_cal=0, cal_ids=len(cal_ids)), parts={})
for p in W:
    W[p].sort(key=lambda w: (w["domain"], w["subtype"], w["source_id"]))
    torch.save(W[p], f"{D}/pq_{p}.pt")
    h = hashlib.sha256()
    for w in W[p]: h.update(json.dumps([w["source_id"], w["ids"]]).encode())
    by = {}
    for w in W[p]:
        k = w["domain"]; d = by.setdefault(k, dict(windows=0, tokens=0, scored=0, subtypes={}, segments={s: 0 for s in SEG}, written=0, kinds={}))
        n = len(w["ids"]); d["windows"] += 1; d["tokens"] += n; d["scored"] += n - 1 - w["score_from"]
        d["subtypes"][w["subtype"]] = d["subtypes"].get(w["subtype"], 0) + 1; d["kinds"][w["kind"]] = d["kinds"].get(w["kind"], 0) + 1
        for t in range(w["score_from"], n - 1): d["segments"][SEG[w["lab"][t + 1]]] += 1; d["written"] += w["written"][t + 1]
    meta["parts"][p] = dict(windows=len(W[p]), tokens=sum(len(w["ids"]) for w in W[p]), sha256=h.hexdigest(), by_domain=by,
                            windows_list=[dict(domain=w["domain"], subtype=w["subtype"], kind=w["kind"], source_id=w["source_id"], dataset=w["dataset"], effort=w["effort"], tokens=len(w["ids"]),
                                               truncated=w.get("truncated"), rounds=w.get("rounds")) for w in W[p]])
    print(p, "fenêtres", len(W[p]), "jetons", meta["parts"][p]["tokens"], "sha256", h.hexdigest()[:16])
    for k, d in by.items(): print("   %-13s fen %3d  jetons %7d  notés %7d  écrits par le modèle %6d  %s  %s" % (k, d["windows"], d["tokens"], d["scored"], d["written"], d["subtypes"], {s: v for s, v in d["segments"].items() if v}))
print("écartées :", skipped)
print("recoupées à 12288 :", recut)
json.dump(meta, open(f"{RES}/protocol_pq.json", "w"), ensure_ascii=False, indent=1)
