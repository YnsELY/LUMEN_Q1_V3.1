"""Formic V2 — calibration `cal_B` = `cal_w` entière (640 documents) + les 153 documents agentiques de `cal_A` (trajectoires réelles et
sessions écrites par le professeur). Dérivé de build_cal_agentic_v2.py (étape final). But : garder le gain agentique de V2-cal sans
retirer de texte brut (V2-cal perd 3,7 % sur le code parce que cal_A réduit le code, la prose et le multilingue).
Sorties : cal_B.pt, cal_B_lab.pt (étiquettes de segment, connues pour les 153 documents agentiques), cal_B_meta.json"""
import json, torch
D = "/workspace/work_v2/data"
Xw = torch.load(f"{D}/cal_w.pt"); mw = json.load(open(f"{D}/cal_w_meta.json"))
XA = torch.load(f"{D}/cal_A.pt"); LA = torch.load(f"{D}/cal_A_lab.pt"); mA = json.load(open(f"{D}/cal_A_meta.json"))
sel = [i for i, d in enumerate(mA["docs"]) if d["domain"].startswith("agentic")]
X = torch.cat([Xw, XA[sel]]); lab = torch.cat([torch.zeros(Xw.shape, dtype=torch.uint8), LA["lab"][sel]]); known = torch.cat([torch.zeros(Xw.shape[0], dtype=torch.bool), LA["known"][sel]])
torch.save(X, f"{D}/cal_B.pt"); torch.save(dict(lab=lab, known=known), f"{D}/cal_B_lab.pt")
comp = {}
for d in mw["docs"] + [mA["docs"][i] for i in sel]: comp[d["domain"]] = comp.get(d["domain"], 0) + 1
json.dump(dict(n_docs=int(X.shape[0]), tokens=int(X.numel()), composition=comp, labelled_docs=int(known.sum()), docs=mw["docs"] + [mA["docs"][i] for i in sel]), open(f"{D}/cal_B_meta.json", "w"), ensure_ascii=False, indent=0)
print("cal_B", tuple(X.shape), comp)
