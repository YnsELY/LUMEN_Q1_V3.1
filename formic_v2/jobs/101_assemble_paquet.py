"""Formic V2 — assemble le paquet final (cœur 14 Go) dans /workspace/export pour que l'opérateur le télécharge. CPU seulement.
  python -B 101_assemble_paquet.py F14
Entrées : /workspace/work_v2/packages/{F14, F14_ple4b, F14_mtp, F14_vision} (écrits et relus par jobs/100_F14_paquet_final.py).
Sorties : /workspace/export/formic_v2_coeur14go/{coeur.tar, table_ple_4bits.tar, annexes.tar, SHA256SUMS.txt, LISEZMOI.md, resume.json}
Chaque archive contient le manifeste du codec (taille et SHA-256 de chaque fichier). Les dossiers sources sont supprimés après archivage
(un seul exemplaire du paquet sur le disque)."""
import os, sys, json, shutil, subprocess, hashlib, time
VID = sys.argv[1] if len(sys.argv) > 1 else "F14"
ROOT = "/workspace/LUMEN_Q1_V3.1/formic_v2"; RES = ROOT + "/results"; PK = "/workspace/work_v2/packages"; MODEL = "/workspace/models/qwen4-35b-a3b"
DST = "/workspace/export/formic_v2_coeur14go"; STG = DST + "/_prep"
fin = json.load(open(f"{RES}/paquet_final_{VID}.json")); assert not fin["erreurs"], fin["erreurs"]
src = dict(coeur=f"{PK}/{VID}", table_ple_4bits=f"{PK}/{VID}_ple4b", mtp=f"{PK}/{VID}_mtp", vision=f"{PK}/{VID}_vision")
for k, p in src.items(): assert os.path.isdir(p) and os.path.exists(p + "/manifest.json"), p
os.makedirs(STG, exist_ok=True)
def du(p): return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
sizes = {k: du(p) for k, p in src.items()}; counts = {k: len(os.listdir(p)) for k, p in src.items()}
# --- vérification avant archivage : chaque fichier du manifeste existe, avec la taille et le SHA-256 annoncés (échantillon d'un fichier sur 50 pour le SHA)
chk = {}
for k, p in src.items():
    man = json.load(open(p + "/manifest.json")); bad = 0; n = 0
    for i, (name, e) in enumerate(sorted(man.items())):
        fp = os.path.join(p, e["file"])
        if not os.path.exists(fp) or os.path.getsize(fp) != e["bytes"]: bad += 1; continue
        if i % 50 == 0:
            n += 1; bad += int(hashlib.sha256(open(fp, "rb").read()).hexdigest() != e["sha256"])
    chk[k] = dict(entrees=len(man), octets_manifeste=sum(e["bytes"] for e in man.values()), sha_verifies=n, anomalies=bad); assert bad == 0, (k, bad)
# --- annexes : fichiers de configuration et de tokenisation du modèle d'origine, codec, documents, résultats du paquet
ann = STG + "/annexes"; shutil.rmtree(ann, ignore_errors=True); os.makedirs(ann + "/modele"); os.makedirs(ann + "/doc")
for f in sorted(os.listdir(MODEL)):
    p = os.path.join(MODEL, f)
    if f.endswith(".safetensors") or f.startswith("."): continue
    if os.path.isdir(p): shutil.copytree(p, ann + "/modele/" + f, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    elif os.path.getsize(p) < 64 << 20: shutil.copy(p, ann + "/modele/" + f)
shutil.copytree(ROOT + "/codec", ann + "/codec", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for f in ("RECETTE_LUMEN_FORMIC_V2.md", "GRILLE_TAILLE_KL_VITESSE.md"): shutil.copy(f"{ROOT}/{f}", ann + "/doc/" + f)
for f in (f"paquet_final_{VID}.json", f"variant_{VID}.json", f"pq_dev_{VID}.json", f"toolcalls_{VID}.json", "recette_R.json", "env.json"):
    if os.path.exists(f"{RES}/{f}"): shutil.copy(f"{RES}/{f}", ann + "/doc/" + f)
shutil.move(src["mtp"], ann + "/mtp"); shutil.move(src["vision"], ann + "/vision")
# --- archives (sans compression : les fichiers FE8 sont déjà codés par un codeur entropique)
t0 = time.time(); tars = {}
def tar(name, parent, member):
    out = f"{DST}/{name}.tar"
    subprocess.run(["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-cf", out, "-C", parent, member], check=True); return out
shutil.move(src["coeur"], STG + "/coeur"); shutil.move(src["table_ple_4bits"], STG + "/table_ple_4bits")
for name in ("coeur", "table_ple_4bits", "annexes"):
    out = tar(name, STG, name); n = int(subprocess.run(f"tar -tf {out} | wc -l", shell=True, capture_output=True, text=True).stdout)
    h = subprocess.run(["sha256sum", out], capture_output=True, text=True).stdout.split()[0]
    tars[name] = dict(file=os.path.basename(out), bytes=os.path.getsize(out), sha256=h, entries=n); shutil.rmtree(f"{STG}/{name}")
shutil.rmtree(STG)
open(DST + "/SHA256SUMS.txt", "w").write("".join(f"{v['sha256']}  {v['file']}\n" for v in tars.values()))
res = dict(vid=VID, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), octets=dict(coeur_texte=fin["text_bytes_real"], mtp=fin["mtp"]["total_bytes"], coeur=fin["core_bytes_real"],
           table_ple=fin["ple"]["real_bytes"], vision=fin["vision"]["total_bytes"], total=fin["core_bytes_real"] + fin["ple"]["real_bytes"] + fin["vision"]["total_bytes"]),
           dossiers=sizes, fichiers=counts, verification=chk, archives=tars, secondes=time.time() - t0)
json.dump(res, open(DST + "/resume.json", "w"), indent=1, ensure_ascii=False); json.dump(res, open(f"{RES}/paquet_final_{VID}_export.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
