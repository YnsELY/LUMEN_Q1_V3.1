# Formic V2 — vitesse de génération sur le pod (graphe PyTorch de Transformers, poids en BF16, sans noyaux compilés).
# Sur le pod, Formic V2 est exécuté poids décodés en BF16 : même graphe et mêmes formes que le professeur, donc même vitesse.
import sys, time, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, q4_ple as P, q4_campaign as C, gguf_load as G
for m in (Q, G): importlib.reload(m)
Q.init(model); G.restore_ple(model); Q.restore_teacher(); P.uninstall()
msgs = [{"role": "user", "content": "Explique en détail le fonctionnement d'un moteur à combustion interne."}]
txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
ids = tok(txt, return_tensors="pt")["input_ids"].cuda()
out = {}
for bs, n in ((1, 128), (8, 128), (32, 128)):
    x = ids.repeat(bs, 1); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n, do_sample=False)
    torch.cuda.synchronize(); dt = time.time() - t; g = (y.shape[1] - x.shape[1])
    out[bs] = dict(new_tokens=g, s=round(dt, 2), tok_s_par_flux=round(g / dt, 2), tok_s_total=round(bs * g / dt, 1))
    print(f"[vitesse] lot {bs} : {g} jetons en {dt:.1f}s -> {g/dt:.2f} jeton/s par flux, {bs*g/dt:.1f} jeton/s au total", flush=True)
x = torch.randint(1000, 100000, (1, 8192)).cuda(); torch.cuda.synchronize(); t = time.time()
with torch.no_grad(): model(input_ids=x, logits_to_keep=1)
torch.cuda.synchronize(); dt = time.time() - t; out["prefill_8192"] = dict(s=round(dt, 2), tok_s=round(8192 / dt))
print(f"[vitesse] lecture d'un prompt de 8192 jetons : {dt:.1f}s -> {8192/dt:.0f} jetons/s", flush=True)
json.dump(out, open(C.RES + "/vitesse_pod.json", "w"), indent=1)
