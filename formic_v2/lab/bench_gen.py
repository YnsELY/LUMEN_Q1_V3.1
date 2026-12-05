"""Formic V2 — génération par lots pour les benchmarks publics (BFCL, EvalPlus). Nouveau fichier (5 décembre 2026).
Génération gloutonne, mêmes lots et même ordre pour tous les modèles (comparaison appariée). Les sorties brutes (identifiants de
jetons) sont écrites au fil de l'eau dans un fichier .jsonl ; la notation se fait à part, hors GPU."""
import os, json, time
import torch
import q4_agent as A
from transformers import StoppingCriteria, StoppingCriteriaList


class StopText(StoppingCriteria):
    """Arrête une ligne dès que le texte généré contient `text` (regardé sur les derniers jetons générés)."""
    def __init__(self, tok, T, text, tail=12): self.tok = tok; self.T = T; self.text = text; self.tail = tail; self.done = None
    def __call__(self, input_ids, scores, **kw):
        n, L = input_ids.shape
        if self.done is None: self.done = torch.zeros(n, dtype=torch.bool, device=input_ids.device)
        if L > self.T:
            tails = input_ids[:, max(self.T, L - self.tail):].tolist()
            for r in range(n):
                if not self.done[r] and self.text in self.tok.decode(tails[r]): self.done[r] = True
        return self.done.clone()


class NoCallCutoff(StoppingCriteria):
    """Arrête une ligne qui a écrit `n` jetons sans ouvrir d'appel d'outil (jeton <tool_call>) : elle est comptée « sans appel ».
    Une ligne qui a ouvert un appel continue jusqu'à la fin de son tour. Même règle pour tous les modèles (voir bench_bfcl.score)."""
    def __init__(self, T, n): self.T = T; self.n = n
    def __call__(self, input_ids, scores, **kw):
        L = input_ids.shape[1]
        if L - self.T < self.n: return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return ~(input_ids[:, self.T:self.T + self.n] == A.TC_O).any(1)


@torch.no_grad()
def generate(model, tok, items, out_path, max_bs=64, budget=1.2e8, stop_text=None, nocall_cutoff=None, log=print):
    """items : dict(id, prompt [identifiants], max_new). Reprend un fichier existant (les id déjà écrits sont sautés)."""
    done = set()
    if os.path.exists(out_path): done = {json.loads(l)["id"] for l in open(out_path)}
    todo = sorted((it for it in items if it["id"] not in done), key=lambda it: (it["max_new"], -len(it["prompt"]), it["id"]))
    f = open(out_path, "a"); i = 0; t0 = time.time(); ntok = 0; nb = 0
    while i < len(todo):
        T = len(todo[i]["prompt"]); mn = todo[i]["max_new"]; bs = max(1, min(max_bs, int(budget / ((T + mn) ** 2))))
        batch = [todo[i]]; i += 1
        while i < len(todo) and len(batch) < bs and todo[i]["max_new"] == mn: batch.append(todo[i]); i += 1
        x = torch.full((len(batch), T), A.EOT, dtype=torch.long); am = torch.zeros((len(batch), T), dtype=torch.long)
        for r, it in enumerate(batch):
            p = it["prompt"]; x[r, T - len(p):] = torch.tensor(p); am[r, T - len(p):] = 1
        crit = ([StopText(tok, T, stop_text)] if stop_text else []) + ([NoCallCutoff(T, nocall_cutoff)] if nocall_cutoff else [])
        kw = dict(stopping_criteria=StoppingCriteriaList(crit)) if crit else {}
        t = time.time()
        o = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=mn, do_sample=False, pad_token_id=A.EOT, eos_token_id=[A.IM_END, A.EOT], **kw)
        steps = o.shape[1] - T
        for r, it in enumerate(batch):
            new = o[r, T:].tolist(); f.write(json.dumps(dict(id=it["id"], n_prompt=len(it["prompt"]), new=new)) + "\n"); ntok += len(new)
        f.flush(); nb += 1; del o; torch.cuda.empty_cache()
        if nb % 5 == 1 or i >= len(todo):
            log("    lot %d : %d invites (T=%d, max %d) : %d pas en %.0fs ; %d/%d faits en %.0fs" % (nb, len(batch), T, mn, steps, time.time() - t, i, len(todo), time.time() - t0))
    f.close()
    return dict(n=len(todo), seconds=time.time() - t0, batches=nb)
