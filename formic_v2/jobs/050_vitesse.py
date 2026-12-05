"""Formic V2 — phase D, § 7.2 et § 7.3 : ce qui tient en mémoire par machine et modèle de vitesse (ESTIMÉ, à étalonner).
Nouveau fichier. CPU seulement. Usage : python -B 050_vitesse.py VID1 VID2 ...  (lit results/variant_<VID>.json)

Modèle : temps par passe du modèle principal = octets lus / (bande passante × eta) + lancements × t_l
  * octets lus par jeton = somme sur les familles (poids lus par jeton × débit réel de la famille) ; les experts ne lisent que 8 experts
    sur 256 par couche ; la tête, DeltaNet, QSA, l'expert partagé, les connexions hyper et les routeurs sont lus en entier ;
  * lancements = nombre de matrices appliquées par jeton (une par linéaire, une par expert et par matrice d'expert) ;
  * eta et t_l sont étalonnés sur les deux points fournis par l'opérateur pour chaque machine (mandat § 1.3) :
    Formic V1 (dense, tout lu à chaque jeton) et Formic V1.5 (MoE, beaucoup de petites matrices). Deux équations, deux inconnues.
Hypothèses sur V1 et V1.5 (ESTIMÉES d'après les rapports du dépôt, les runtimes n'étant pas dans cette branche) :
  V1   : 26,893 Mds de poids E8 à 2,808 bpw (9,439 Go) moins `embed` (~0,45 Go, une ligne par jeton) = 8,99 Go lus ; ~500 matrices par jeton ;
  V1.5 : experts 8 × 7,963 M × 48 applications à 2,44 bpw (0,933 Go) + attention 948 M à 3,44 bpw (0,408 Go) + tête 461 M à 3,52 bpw
         (0,203 Go) + portes d'attention en BF16 (~0,03 Go) = 1,57 Go lus ; ~1 100 matrices par jeton (48 applications × 23).
Spéculation MTP : une passe traite 2 jetons (le dernier validé et le jeton proposé) : matrices denses lues une fois, experts des deux
jetons (jusqu'à 16 par couche), plus la couche MTP ; elle produit 1 + a jetons, a = taux d'acceptation MESURÉ (results/mtp_acceptance.json).
"""
import json, sys, math
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
INV = json.load(open(RES + "/inventaire_qwen4.json"))
PT = INV["per_token_params"]
# --- étalonnage sur V1 et V1.5 (jetons/s fournis par l'opérateur, mandat § 1.3)
CAL = dict(v1=dict(bytes=8.99e9, launches=500), v15=dict(bytes=1.57e9, launches=1100))
MEAS = {"RTX 3090": dict(bw=936e9, v1=64.0, v15=68.0), "MacBook Air M3 24 Go": dict(bw=100e9, v1=9.6, v15=17.0)}
def fit(bw, s1, s15):
    a1, l1 = CAL["v1"]["bytes"] / bw, CAL["v1"]["launches"]; a2, l2 = CAL["v15"]["bytes"] / bw, CAL["v15"]["launches"]
    t1, t2 = 1 / s1, 1 / s15                       # a1/eta + l1*t = t1 ; a2/eta + l2*t = t2
    inv_eta = (t1 * l2 - t2 * l1) / (a1 * l2 - a2 * l1); t = (t1 - a1 * inv_eta) / l1
    return 1 / inv_eta, t
FIT = {k: fit(v["bw"], v["v1"], v["v15"]) for k, v in MEAS.items()}
ETA_CUDA, TL_CUDA = FIT["RTX 3090"]; ETA_MPS, TL_MPS = FIT["MacBook Air M3 24 Go"]
MACH = [  # nom, mémoire totale (Go), utilisable par le GPU pour le modèle (Go), bande passante publiée (o/s), eta, t_l, note
    ("RTX 3060 Ti 8 Go", 8, None, 448e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 3060 12 Go", 12, None, 360e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 4070 12 Go", 12, None, 504e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 5070 12 Go", 12, None, 672e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 4060 Ti 16 Go", 16, None, 288e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 5060 Ti 16 Go", 16, None, 448e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 3090 24 Go", 24, None, 936e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("MacBook Air M3 24 Go", 24, 16.0, 100e9, ETA_MPS, TL_MPS, "mps"), ("MacBook M4 16 Go", 16, 10.5, 120e9, ETA_MPS, TL_MPS, "mps")]
# --- mémoire hors poids (estimée)
KV_PER_TOKEN = 10 * 2 * 256 * 2 * 2          # 10 couches QSA × 2 têtes clé-valeur × 256 × (clé + valeur) × 2 octets (FP16)
IDX_PER_TOKEN = 10 * 128 * 2 / 4             # clés compressées de l'indexeur : 128 × FP16 par groupe de 4 jetons
DELTA_STATE = 30 * 32 * 128 * 128 * 4        # état récurrent DeltaNet : 30 couches × 32 têtes × 128 × 128 en FP32 (indépendant du contexte)
RUNTIME = 0.8e9; DISPLAY = 0.5e9             # contexte CUDA / Metal, tampons, logits ; affichage sur une carte de bureau
def overhead(ctx): return RUNTIME + DELTA_STATE + ctx * (KV_PER_TOKEN + IDX_PER_TOKEN)
# --- lancements par jeton
L_LAYER = dict(experts=16, partage=3, routeur=1, hc=6); L_DN = 6; L_QSA = 5
def launches(batched_experts=False):
    per = (2 if batched_experts else 16) + 3 + 1 + 6
    return 30 * (per + L_DN) + 10 * (per + L_QSA) + 6
def bytes_per_token(bpw):
    b = 0.0
    for f, n in PT.items():
        if f == "ple_table": b += n * 4.0 / 8; continue
        b += n * bpw.get(f, 16.0) / 8
    return b
def speed(bpw, m, mode, acc=None):
    """mode : 'pess' (t_l × 1,3, sans MTP), 'central' (étalonné, sans MTP), 'central_mtp', 'opt' (experts groupés en un lancement par matrice, MTP)."""
    name, mem, usable, bw, eta, tl, kind = m
    B = bytes_per_token(bpw); L = launches(mode == "opt")
    if mode == "pess": return 1 / (B / (bw * eta) + L * tl * 1.3)
    if mode == "central" or acc is None: return 1 / (B / (bw * eta) + L * tl)
    # MTP : 2 jetons par passe ; experts des deux jetons ; + couche MTP (experts 8 × 3,146 M, attention 28,6 M, hc 12,6 M, partagé 3,1 M, fc 8,4 M) et une seconde tête
    Bm = B + PT["experts"] * bpw["experts"] / 8 + (8 * 3145728 + 28.6e6 + 12.6e6 + 3.1e6 + 8.4e6) * 4.0 / 8
    Lm = L + (40 * (2 if mode == "opt" else 16)) + 35
    return (1 + acc) / (Bm / (bw * eta) + Lm * tl)
def fam_bpw(info):
    b = {k: v for k, v in info["ideal_bykind"].items()}; out = dict(experts=b["experts"], partage=b["partage"], deltanet=b["deltanet"], qsa=b["qsa"], tete=b["tete"], embed=b["embed"])
    out["hc"] = b.get("hc", 16.0); out["indexeur"] = b.get("indexeur", 16.0); out["ple_proj"] = b.get("ple_proj", 16.0); out["routeur"] = 16.0; out["petits"] = 16.0
    return out
if __name__ == "__main__":
    try: acc = json.load(open(RES + "/mtp_acceptance.json"))
    except Exception: acc = None
    out = dict(calibration=dict(assumptions=CAL, measured=MEAS, fit={k: dict(eta=v[0], t_launch_us=v[1] * 1e6) for k, v in FIT.items()}),
               overhead=dict(runtime=RUNTIME, display=DISPLAY, deltanet_state=DELTA_STATE, kv_per_token=KV_PER_TOKEN, index_per_token=IDX_PER_TOKEN,
                             ctx_4k=overhead(4096), ctx_32k=overhead(32768)), launches=dict(base=launches(False), experts_batched=launches(True)), points={})
    print("étalonnage :", {k: "eta=%.3f t_l=%.1f µs" % (v[0], v[1] * 1e6) for k, v in FIT.items()}, "; lancements par jeton", launches(False), "(experts groupés :", launches(True), ")")
    print("mémoire hors poids : 4 k jetons %.2f Go, 32 k jetons %.2f Go (dont exécution %.1f, état DeltaNet %.3f)" % (overhead(4096) / 1e9, overhead(32768) / 1e9, RUNTIME / 1e9, DELTA_STATE / 1e9))
    for vid in sys.argv[1:]:
        v = json.load(open(f"{RES}/variant_{vid}.json")); info = v["info"]; bpw = fam_bpw(info); core = info["core_bytes_real"]
        a = None
        if acc: a = (acc.get(vid) or acc.get("eleve") or {}).get("acceptance")
        P = dict(core_bytes=core, bpw=bpw, bytes_per_token=bytes_per_token(bpw), acceptance_used=a, machines={})
        print("\n%s : cœur %.3f Go, octets lus par jeton %.3f Go, acceptation MTP %s" % (vid, core / 1e9, P["bytes_per_token"] / 1e9, "%.1f %%" % (100 * a) if a is not None else "non mesurée"))
        for m in MACH:
            name, mem, usable, bw, eta, tl, kind = m
            cap = (usable * 1e9) if usable else (mem * 1e9 - DISPLAY)
            fit4, fit32 = core + overhead(4096) <= cap, core + overhead(32768) <= cap
            r = dict(fits_4k=fit4, fits_32k=fit32, headroom_4k_gb=(cap - core - overhead(4096)) / 1e9, pess=speed(bpw, m, "pess"), central=speed(bpw, m, "central"),
                     central_mtp=speed(bpw, m, "central_mtp", a), opt=speed(bpw, m, "opt", a))
            P["machines"][name] = r
            print("  %-22s %s (marge %+.1f Go à 4 k ; 32 k : %s) ; ~%.0f j/s [%.0f ; %.0f] ; avec MTP ~%.0f" % (name, "tient" if fit4 else "NE TIENT PAS", r["headroom_4k_gb"], "tient" if fit32 else "non",
                                                                                                       r["central"], r["pess"], r["opt"], r["central_mtp"]))
        out["points"][vid] = P
    json.dump(out, open(RES + "/vitesse.json", "w"), indent=1, ensure_ascii=False)
