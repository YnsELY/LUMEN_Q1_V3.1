"""Formic V2 — contextes ToolACE / glaive de CALIBRATION à faire écrire par le professeur (pour cal_A). Dérivé de build_data_v2.py.
Plages disjointes de dev/conf et des documents de cal_w : ToolACE 6000-6999, glaive 40000-42999. Sortie : gen_contexts_cal.jsonl"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.argv = [sys.argv[0], "none"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_data_v2 as B
out = []; n = 0
for j, r in enumerate(B.stream("Team-ACE/ToolACE", split="train")):
    if j < 6000: continue
    if j >= 7000 or n >= 28: break
    try: msgs, tools = B.toolace_conv(r)
    except Exception: continue
    fu = [m for m in msgs if m["role"] == "user"][:1]
    if not fu or not any(m.get("tool_calls") for m in msgs): continue
    out.append(dict(part="cal", domain="agentic", subtype="toolace_gen" if n < 18 else "many_tools", source_id=f"toolace/{j}", dataset="Team-ACE/ToolACE", messages=fu, tools=tools,
                    effort=B.eff3(n), max_new=384, sim=dict(kind="dataset", ref=msgs))); n += 1
g = 0
for j, r in enumerate(B.stream("glaiveai/glaive-function-calling-v2", split="train").skip(40000)):
    if j >= 3000 or g >= 8: break
    try: msgs, tools = B.glaive_conv(r)
    except Exception: continue
    out.append(dict(part="cal", domain="agentic", subtype="glaive_gen", source_id=f"glaive/{40000 + j}", dataset="glaiveai/glaive-function-calling-v2", messages=msgs[:1], tools=tools,
                    effort=B.eff3(g + 1), max_new=384, sim=dict(kind="dataset", ref=msgs))); g += 1
with open(f"{B.D}/gen_contexts_cal.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("contextes de calibration", len(out))
