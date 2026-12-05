"""Formic V2 — instancie jobs/110_gguf_template.py pour les GGUF concurrents autorisés par l'opérateur (05/12/2026, liste « mixte »).
Usage : python -B 111_make_gguf_jobs.py            -> écrit jobs/11xx_gguf_<tag>.py (un par GGUF)
Les fichiers sont attendus dans /workspace/work_v2/gguf/<auteur>/ (lab/gguf_fetch.py) ; un GGUF est supprimé après sa mesure."""
import os
J = os.path.dirname(os.path.abspath(__file__)); G = "/workspace/work_v2/gguf"
U = G + "/unsloth/"; PLE_U = U + "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf"   # même SHA-256 (419b9385…) pour toutes les parties 2 « UD » du dépôt jusqu'à Q4
LIST = [("110a", "unsloth_UD-IQ2_S", [U + "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf", PLE_U]),
        ("110b", "bartowski_IQ2_S", [G + "/bartowski/Qwen4-35B-A3B-IQ2_S.gguf"]),
        ("110c", "IsValorum_APEX-MiniPlus-V3", [G + "/IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-00001-of-00002.gguf", G + "/IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-00002-of-00002.gguf"]),
        ("110d", "unsloth_UD-IQ3_XXS", [U + "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", PLE_U])]
tpl = open(J + "/110_gguf_template.py").read().split("\n", 1)[1]
for num, tag, files in LIST:
    p = f"{J}/{num}_gguf_{tag}.py"
    if os.path.exists(p): continue
    open(p, "w").write(f"TAG = {tag!r}; FILES = {files!r}; TOOLCALLS = False\n" + tpl); print("écrit", p)
