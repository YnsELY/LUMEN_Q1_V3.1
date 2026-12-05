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
GIB = 2 ** 30
# Mémoire en Gio : les « Go » commerciaux des cartes graphiques et des Mac sont des Gio (une carte « 12 Go » annonce 12 288 Mio, soit
# 12,88 Go ; les tailles de paquet de ce projet sont en Go décimaux). Corrigé le 5 décembre 04:20 UTC : la première version comptait
# les cartes en Go décimaux et sous-estimait donc ce qui tient (de 0,6 Go sur 8 Gio à 1,8 Go sur 24 Gio).
# Mac : part de la mémoire unifiée utilisable par le GPU = 2/3 (limite par défaut de Metal sur les machines de moins de 36 Go, publié
# par les journaux de llama.cpp / MLX : recommendedMaxWorkingSetSize ; HYPOTHÈSE à vérifier sur la machine).
MACH = [  # nom, mémoire (Gio), part utilisable par le GPU (None = tout, moins l'affichage), bande passante publiée (o/s), eta, t_l, type
    ("RTX 3060 Ti 8 Go", 8, None, 448e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 3060 12 Go", 12, None, 360e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 4070 12 Go", 12, None, 504e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 5070 12 Go", 12, None, 672e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 4060 Ti 16 Go", 16, None, 288e9, ETA_CUDA, TL_CUDA, "cuda"), ("RTX 5060 Ti 16 Go", 16, None, 448e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("RTX 3090 24 Go", 24, None, 936e9, ETA_CUDA, TL_CUDA, "cuda"),
    ("MacBook Air M3 24 Go", 24, 2 / 3, 100e9, ETA_MPS, TL_MPS, "mps"), ("MacBook M4 16 Go", 16, 2 / 3, 120e9, ETA_MPS, TL_MPS, "mps")]
def capacity(m): return m[1] * GIB * m[2] if m[2] else m[1] * GIB - DISPLAY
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
def fam_bpw(vid):
    """Débits RÉELS par famille (octets des fichiers FE8 du manifeste / nombre de poids). Corrigé le 5 décembre 04:52 UTC : la première
    version lisait le coût idéal de la passe (info["ideal_bykind"]), qui est faux au-delà de ~8 bpw (connexions hyper des cœurs de 18 Go
    et plus : 23,9 bpw « idéaux » pour 8,46 bpw réels à 21 Go), ce qui gonflait les octets lus par jeton des grands cœurs."""
    import collections
    m = json.load(open(f"{RES}/manifests/manifest_{vid}.json")); B = collections.Counter(); N = collections.Counter()
    for k, e in m.items():
        if e["kind"] != "e8": continue
        f = ("experts" if ".mlp.experts." in k else "partage" if "shared_expert" in k else "hc" if "hyper_connection" in k else "deltanet" if ".linear_attn." in k
             else "qsa" if ".self_attn." in k else "tete" if "lm_head" in k else "embed" if "embed" in k else None)
        assert f, k
        B[f] += e["bytes"]; N[f] += e["shape"][0] * e["shape"][1]
    out = {f: 8 * B[f] / N[f] for f in ("experts", "partage", "deltanet", "qsa", "tete", "embed")}
    out["hc"] = 8 * B["hc"] / N["hc"] if N["hc"] else 16.0
    out["indexeur"] = 16.0; out["ple_proj"] = 16.0; out["routeur"] = 16.0; out["petits"] = 16.0
    return out
# --- mode hybride (ESTIMÉ, NON TESTÉ) : le cœur ne tient pas en entier. Les matrices lues en entier à chaque jeton restent en VRAM, `embed`
# passe en RAM (une ligne lue par jeton), les experts les plus sollicités remplissent la VRAM restante, les autres restent en RAM et sont
# envoyés par le PCIe quand le routeur les appelle. Part des activations « froides » : MESURÉE sur la calibration (comptes de routage de
# la passe, results/pass_<VID>.json), experts gardés = les plus sollicités, toutes couches confondues. Débit et surcoût par transfert du
# lien hôte → carte : HYPOTHÈSES non étalonnées (pessimiste, central, optimiste).
PCIE = dict(pess=(3e9, 60e-6), central=(8e9, 30e-6), opt=(16e9, 15e-6))
N_EXPERT_PARAMS = 40 * 256 * (1024 * 2048 + 2048 * 512); EXPERT_READS = 40 * 8
def hybrid(vid, bpw, m, core):
    import os
    if m[6] != "cuda" or not os.path.exists(f"{RES}/pass_{vid}.json"): return None
    exp_bytes = N_EXPERT_PARAMS * bpw["experts"] / 8; embed_bytes = 248320 * 2048 * bpw["embed"] / 8
    f = (capacity(m) - overhead(4096) - (core - exp_bytes - embed_bytes)) / exp_bytes
    if f <= 0: return None
    f = min(f, 1.0)
    cov = json.load(open(f"{RES}/pass_{vid}.json"))["coverage"]; cnt = sorted((c for l in cov.values() for c in l["counts"]), reverse=True)
    cold = 1 - sum(cnt[:int(f * len(cnt))]) / sum(cnt)
    per_tok = PT["experts"] * bpw["experts"] / 8; out = dict(expert_fraction_vram=f, cold_activation_fraction=cold, cold_reads_per_token=EXPERT_READS * cold, cold_bytes_per_token=per_tok * cold)
    for mode, (rate, tx) in PCIE.items():
        base = 1 / speed(bpw, m, "pess" if mode == "pess" else "central")
        out[mode] = 1 / (base + cold * per_tok / rate + cold * EXPERT_READS * tx)
    return out
def acceptance_for(vid, core, acc):
    """Taux d'acceptation du MTP pour une taille : mesuré avec cet élève ; sinon interpolé entre les élèves mesurés voisins, sur le
    logarithme de l'écart au taux du professeur (l'acceptation sature vers celle du professeur quand la taille monte) ; au-delà du plus
    gros élève mesuré : sa valeur."""
    import os
    if not acc: return None, "non mesurée"
    if vid in acc: return acc[vid]["acceptance"], "mesurée"
    try: a_t = json.load(open(RES + "/mtp_acceptance_professeur.json"))["professeur_mtp_4bpw"]["acceptance"]
    except Exception: a_t = 1.0
    pts = []
    for k, v in acc.items():
        if k not in ("eleve", "R6p3") and os.path.exists(f"{RES}/variant_{k}.json"): pts.append(      # R6p3 : passe à tête écrasée, hors grille (refaite : R6p3b)
            (json.load(open(f"{RES}/variant_{k}.json"))["info"]["core_bytes_real"], v["acceptance"], k))
    pts.sort()
    if not pts: return None, "non mesurée"
    if core <= pts[0][0]: return pts[0][1], "celle de %s" % pts[0][2]
    if core >= pts[-1][0]: return pts[-1][1], "celle de %s" % pts[-1][2]
    for (c0, a0, k0), (c1, a1, k1) in zip(pts, pts[1:]):
        if c0 <= core <= c1:
            d0, d1 = max(a_t - a0, 0.002), max(a_t - a1, 0.002); w = (core - c0) / (c1 - c0)
            return a_t - math.exp(math.log(d0) + (math.log(d1) - math.log(d0)) * w), "interpolée entre %s et %s" % (k0, k1)
if __name__ == "__main__":
    import os
    try: acc = json.load(open(RES + "/mtp_acceptance.json"))
    except Exception: acc = None
    per_tok = KV_PER_TOKEN + IDX_PER_TOKEN
    out = dict(pcie_assumptions={k: dict(rate_bytes_per_s=v[0], per_transfer_s=v[1]) for k, v in PCIE.items()}, calibration=dict(assumptions=CAL, measured=MEAS, fit={k: dict(eta=v[0], t_launch_us=v[1] * 1e6) for k, v in FIT.items()}),
               overhead=dict(runtime=RUNTIME, display=DISPLAY, deltanet_state=DELTA_STATE, kv_per_token=KV_PER_TOKEN, index_per_token=IDX_PER_TOKEN,
                             ctx_4k=overhead(4096), ctx_32k=overhead(32768)), launches=dict(base=launches(False), experts_batched=launches(True)),
               machines={m[0]: dict(mem_gib=m[1], gpu_fraction=m[2], cap_bytes=capacity(m), max_core_4k=capacity(m) - overhead(4096), max_core_32k=capacity(m) - overhead(32768),
                                    bandwidth=m[3]) for m in MACH}, points={})
    print("étalonnage :", {k: "eta=%.3f t_l=%.1f µs" % (v[0], v[1] * 1e6) for k, v in FIT.items()}, "; lancements par jeton", launches(False), "(experts groupés :", launches(True), ")")
    print("mémoire hors poids : 4 k jetons %.2f Go, 32 k jetons %.2f Go (dont exécution %.1f, état DeltaNet %.3f)" % (overhead(4096) / 1e9, overhead(32768) / 1e9, RUNTIME / 1e9, DELTA_STATE / 1e9))
    print("cœur maximal (Go) à 4 k / 32 k jetons :", {m[0]: "%.2f / %.2f" % ((capacity(m) - overhead(4096)) / 1e9, (capacity(m) - overhead(32768)) / 1e9) for m in MACH})
    for vid in sys.argv[1:]:
        v = json.load(open(f"{RES}/variant_{vid}.json")); info = v["info"]; bpw = fam_bpw(vid); core = info["core_bytes_real"]
        a, how = acceptance_for(vid, core, acc)
        P = dict(core_bytes=core, bpw=bpw, bytes_per_token=bytes_per_token(bpw), acceptance_used=a, acceptance_source=how, machines={})
        print("\n%s : cœur %.3f Go, octets lus par jeton %.3f Go, acceptation MTP %s" % (vid, core / 1e9, P["bytes_per_token"] / 1e9, "%.1f %% (%s)" % (100 * a, how) if a is not None else "non mesurée"))
        for m in MACH:
            name, mem, frac, bw, eta, tl, kind = m
            cap = capacity(m)
            fit4, fit32 = core + overhead(4096) <= cap, core + overhead(32768) <= cap
            r = dict(fits_4k=fit4, fits_32k=fit32, headroom_4k_gb=(cap - core - overhead(4096)) / 1e9, headroom_32k_gb=(cap - core - overhead(32768)) / 1e9,
                     max_ctx_tokens=max(0, int((cap - core - RUNTIME - DELTA_STATE) / per_tok)), pess=speed(bpw, m, "pess"), central=speed(bpw, m, "central"),
                     central_mtp=speed(bpw, m, "central_mtp", a), opt=speed(bpw, m, "opt", a))
            if not fit4:
                h = hybrid(vid, bpw, m, core)
                if h: r["hybrid"] = h
            P["machines"][name] = r
            print("  %-22s %s (marge %+.1f Go à 4 k, %+.1f Go à 32 k ; contexte max ~%d k) ; ~%.0f j/s [%.0f ; %.0f] ; avec MTP ~%.0f" % (name, "tient" if fit4 else "NE TIENT PAS", r["headroom_4k_gb"], r["headroom_32k_gb"],
                  r["max_ctx_tokens"] // 1000, r["central"], r["pess"], r["opt"], r["central_mtp"]) + (" ; hybride : %.0f %% des experts en VRAM, %.1f %% d'activations froides, ~%.0f j/s [%.0f ; %.0f]" % (
                  100 * r["hybrid"]["expert_fraction_vram"], 100 * r["hybrid"]["cold_activation_fraction"], r["hybrid"]["central"], r["hybrid"]["pess"], r["hybrid"]["opt"]) if "hybrid" in r else ""))
        out["points"][vid] = P
    json.dump(out, open(RES + "/vitesse.json", "w"), indent=1, ensure_ascii=False)
