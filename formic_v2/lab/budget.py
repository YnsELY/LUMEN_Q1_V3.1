"""Formic V2 — journal du budget du pod (mandat § 0 bis). Usage : python -B budget.py "étape" """
import json, sys, datetime
P = "/workspace/LUMEN_Q1_V3.1/formic_v2/results/budget_pod.json"
d = json.load(open(P)); now = datetime.datetime.now(datetime.timezone.utc)
start = datetime.datetime.fromisoformat(d["depart_pod_utc"]); h = (now - start).total_seconds() / 3600
credit = d["credit_initial_usd"] + sum(a["usd"] for a in d["ajouts_declares_usd"])
e = dict(utc=now.isoformat(timespec="seconds"), etape=sys.argv[1] if len(sys.argv) > 1 else "", heures_ecoulees=round(h, 3),
         depense_estimee_usd=round(h * d["tarif_usd_par_heure"], 2), credit_restant_estime_usd=round(credit - h * d["tarif_usd_par_heure"], 2))
d["journal"].append(e); json.dump(d, open(P, "w"), ensure_ascii=False, indent=1)
hh = int(h); mm = int(round((h - hh) * 60))
print("%d h %02d écoulées, ~%.1f $ dépensés, ~%.1f $ restants" % (hh, mm, e["depense_estimee_usd"], e["credit_restant_estime_usd"]))
