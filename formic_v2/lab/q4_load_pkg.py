"""Formic V2 — charge dans le modèle les poids d'un paquet LUMEN écrit sur disque (cœur : matrices E8 et petits tenseurs BF16).
Nouveau fichier (5 décembre 2026). Même décodage que q4_quant.verify_package (relecture du paquet), mais les poids décodés sont
écrits dans le modèle au lieu d'y être comparés. Le bloc MTP, la Vision et la table PLE ne sont pas touchés ici (la table PLE de
l'élève s'installe avec q4_ple.install)."""
import os, sys, time, shutil
import numpy as np, torch
import q4_quant as Q


@torch.no_grad()
def load(model, pkg, log=print, workers=11):
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, Q.CODEC); import package, package_v2
    lm = model.model.language_model; man = package.load_manifest(pkg); t0 = time.time()
    P = dict(model.named_parameters()); groups = []
    for name in sorted(k for k, v in man.items() if v["kind"] == "e8" and ".mlp.experts." not in k and not k.startswith("mtp.") and not k.startswith("visual.") and not k.startswith("ple_table.")):
        groups.append(([name], None))
    for i in range(len(lm.layers)):
        for which in ("gate_up_proj", "down_proj"):
            names = [f"layers.{i}.mlp.experts.{which}.{e}" for e in range(Q.NE)]
            if names[0] in man: groups.append((names, (i, which)))
    tmp = f"{Q.SHM}/load_{os.path.basename(pkg)}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    nmat = 0; changed = 0
    with ProcessPoolExecutor(workers) as ex:
        jobs = [(pkg, names, f"{tmp}/{k:05d}") for k, (names, _) in enumerate(groups)]
        for (names, key), out in zip(groups, ex.map(package_v2.decode_group, jobs, chunksize=1)):
            U = torch.from_numpy(np.load(out + ".U.npy")).cuda().float(); st = torch.from_numpy(np.load(out + ".s.npy").astype(np.float32)).cuda()
            Wd = (U * (st[:, :, None] / 2)).to(torch.bfloat16)
            if key is None:
                n = names[0]; ref = P["lm_head.weight" if n == "lm_head" else "model.language_model." + n + ".weight"]; Wd = Wd[0]
            else:
                ref = getattr(lm.layers[key[0]].mlp.experts, key[1])
            assert Wd.shape == ref.shape, (names[0], Wd.shape, ref.shape)
            changed += int(not torch.equal(Wd, ref)); ref.copy_(Wd.to(ref.device))
            nmat += len(names); os.remove(out + ".U.npy"); os.remove(out + ".s.npy")
    shutil.rmtree(tmp, ignore_errors=True)
    nraw = 0; rawdiff = 0
    for k, v in man.items():
        if v["kind"] != "raw" or not k.startswith("raw.bf16."): continue
        pn = k[len("raw.bf16."):]
        if pn not in P: continue
        a = torch.from_numpy(package.read_raw(pkg, k).view(np.int16)).view(torch.bfloat16).to(P[pn].device).reshape(P[pn].shape)
        rawdiff += int(not torch.equal(a, P[pn].to(torch.bfloat16))); P[pn].copy_(a.to(P[pn].dtype)); nraw += 1
    log(f"[chargement {os.path.basename(pkg)}] {nmat} matrices E8 écrites dans le modèle ({changed} groupes différents du modèle d'avant) ; {nraw} petits tenseurs ({rawdiff} différents) ; {time.time() - t0:.0f}s")
    return dict(e8_matrices=nmat, groups_changed=changed, raw_tensors=nraw, raw_changed=rawdiff, seconds=time.time() - t0)
