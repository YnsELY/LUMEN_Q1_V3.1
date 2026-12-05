"""Formic V2 — contrôle Vision sur quelques invites image + texte (mandat § 3.3 et § 6.2). Dérivé de formic_inkling/lab/ink_eval.py
(vision_teacher, vision_eval) et de data/build_vision_ink.py.

Images SYNTHÉTIQUES dessinées avec PIL (formes colorées, texte rendu, histogramme, tableau) : aucun téléchargement.
Prétraitement écrit à la main (le processeur d'images officiel demande `torchvision`, absent de l'environnement) selon la convention
Qwen2-VL que le modèle attend : redimensionnement à des multiples de 32, normalisation (x/255 − 0,5)/0,5, 2 images temporelles identiques,
patchs 16 × 16 rangés par blocs de fusion 2 × 2, un `<|image_pad|>` par bloc. Le professeur et l'élève reçoivent les mêmes entrées.
Mesure : réponse gloutonne du professeur (48 jetons, sans pensée), puis KL aux positions de la réponse imposée."""
import os, json, time, torch, torch.nn.functional as F

S = globals().get("S") or {}
D = "/workspace/work_v2/data"; IMG_PAD = 248056


def make_images():
    from PIL import Image, ImageDraw, ImageFont
    def font(sz):
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
            if os.path.exists(p): return ImageFont.truetype(p, sz)
        return ImageFont.load_default()
    out = []
    im = Image.new("RGB", (448, 320), "white"); d = ImageDraw.Draw(im); d.ellipse((40, 60, 200, 220), fill=(220, 30, 30)); d.rectangle((250, 80, 410, 240), fill=(30, 60, 220))
    out.append((im, "Describe the shapes in this image and their colors.", "formes"))
    im = Image.new("RGB", (512, 256), (245, 245, 220)); d = ImageDraw.Draw(im); d.text((30, 90), "LUMEN 42", fill=(0, 0, 0), font=font(72))
    out.append((im, "What text is written in this image? Answer with the text only.", "texte"))
    im = Image.new("RGB", (448, 320), "white"); d = ImageDraw.Draw(im)
    for k, (h, c) in enumerate(((120, (200, 60, 60)), (220, (60, 160, 60)), (70, (60, 60, 200)), (170, (220, 160, 30)))): d.rectangle((50 + 95 * k, 290 - h, 120 + 95 * k, 290), fill=c)
    d.line((30, 290, 430, 290), fill="black", width=3); out.append((im, "This is a bar chart with four bars. Which bar is the tallest (first, second, third or fourth) and what is its color?", "histogramme"))
    im = Image.new("RGB", (512, 320), "white"); d = ImageDraw.Draw(im); f = font(28)
    rows = [("City", "Temp"), ("Paris", "12"), ("Cairo", "31"), ("Oslo", "-3")]
    for r, (a, b) in enumerate(rows):
        d.rectangle((40, 30 + 65 * r, 470, 95 + 65 * r), outline="black", width=2); d.line((260, 30 + 65 * r, 260, 95 + 65 * r), fill="black", width=2)
        d.text((60, 45 + 65 * r), a, fill="black", font=f); d.text((280, 45 + 65 * r), b, fill="black", font=f)
    out.append((im, "Read the table and tell me which city is the warmest and its temperature.", "tableau"))
    im = Image.new("RGB", (384, 384), (20, 20, 40)); d = ImageDraw.Draw(im); d.polygon([(192, 40), (340, 330), (44, 330)], fill=(250, 220, 40)); out.append((im, "What shape is shown and what color is it? What is the background color?", "triangle"))
    im = Image.new("RGB", (512, 256), "white"); d = ImageDraw.Draw(im); d.text((20, 30), "def add(a, b):", fill=(0, 0, 120), font=font(34)); d.text((20, 90), "    return a + b", fill=(0, 0, 120), font=font(34)); d.text((20, 170), "print(add(2, 3))", fill=(0, 0, 120), font=font(34))
    out.append((im, "Transcribe the code in this image and say what it prints.", "code"))
    im = Image.new("RGB", (448, 448), "white"); d = ImageDraw.Draw(im)
    for i in range(4):
        for j in range(4):
            if (i + j) % 2 == 0: d.rectangle((40 + 92 * i, 40 + 92 * j, 132 + 92 * i, 132 + 92 * j), fill=(0, 0, 0))
    out.append((im, "Describe this pattern. How many black squares are there?", "damier"))
    im = Image.new("RGB", (512, 288), (230, 240, 255)); d = ImageDraw.Draw(im); d.text((30, 40), "Réunion à 14 h 30", fill=(120, 0, 0), font=font(44)); d.text((30, 130), "Salle B, 2e étage", fill=(0, 90, 0), font=font(44))
    out.append((im, "Que dit ce panneau ? Réponds en français.", "panneau_fr"))
    return out


def preprocess(im):
    import numpy as np
    w, h = im.size; W = max(64, round(w / 32) * 32); H = max(64, round(h / 32) * 32); im = im.resize((W, H))
    x = torch.from_numpy(np.asarray(im).copy()).float().permute(2, 0, 1) / 255.0; x = (x - 0.5) / 0.5
    x = x[None].repeat(2, 1, 1, 1); gh, gw = H // 16, W // 16
    p = x.reshape(1, 2, 3, gh // 2, 2, 16, gw // 2, 2, 16).permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * 2 * 16 * 16)
    return p, (1, gh, gw)


def build(tok):
    items = []
    for im, q, tag in make_images():
        pv, (t, gh, gw) = preprocess(im)
        ids = tok.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "text", "text": q}]}], add_generation_prompt=True, tokenize=True, reasoning_effort="off")
        k = ids.index(IMG_PAD); n = (gh // 2) * (gw // 2); ids = ids[:k] + [IMG_PAD] * n + ids[k + 1:]
        items.append(dict(tag=tag, question=q, ids=ids, pixel_values=pv, grid=[[t, gh, gw]]))
    S["items"] = items; return items


def _inputs(it, ids):
    x = torch.tensor([ids], device="cuda")
    return dict(input_ids=x, attention_mask=torch.ones_like(x), pixel_values=it["pixel_values"].cuda().to(torch.bfloat16), image_grid_thw=torch.tensor(it["grid"], device="cuda"), mm_token_type_ids=(x == IMG_PAD).int())


@torch.no_grad()
def teacher(model, tok, max_new=48, log=print):
    """Réponse gloutonne du professeur puis états finaux du professeur aux positions de la réponse (appeler avec le professeur)."""
    out = []
    for it in S["items"]:
        x = _inputs(it, it["ids"])
        g = model.generate(**x, max_new_tokens=max_new, do_sample=False, pad_token_id=248044, eos_token_id=[248046, 248044])[0, len(it["ids"]):].tolist()
        full = it["ids"] + g; h = model.model(**_inputs(it, full)).last_hidden_state[0, len(it["ids"]) - 1:-1]
        it["gen"] = g; it["h"] = h.cpu(); out.append((it["tag"], tok.decode(g)[:160].replace("\n", " ")))
        log("  [%s] %s" % out[-1])
    S["T_head"] = model.lm_head.weight.detach().clone()
    return out


@torch.no_grad()
def evaluate(model):
    kls = []; ag = []; by = {}
    for it in S["items"]:
        full = it["ids"] + it["gen"]; h = model.model(**_inputs(it, full)).last_hidden_state[0, len(it["ids"]) - 1:-1]
        lps = F.log_softmax(F.linear(h, model.lm_head.weight).float(), -1); lpt = F.log_softmax(F.linear(it["h"].cuda(), S["T_head"]).float(), -1)
        k = (lpt.exp() * (lpt - lps)).sum(-1).cpu(); a = (lps.argmax(-1) == lpt.argmax(-1)).float().cpu(); kls.append(k); ag.append(a); by[it["tag"]] = float(k.mean())
    k = torch.cat(kls); a = torch.cat(ag)
    return dict(prompts=len(S["items"]), positions=int(k.numel()), kl=float(k.mean()), agree=float(a.mean()), by_prompt=by)


@torch.no_grad()
def set_vision(model, quant):
    """quant=True : charge les poids E8 décodés de la tour Vision (bloc fixed_vision, 5 bpw) ; False : remet ceux du professeur."""
    import q4_model
    if quant:
        W = torch.load(f"{D}/vision_quant_weights.pt"); P = dict(model.named_parameters()); n = 0
        for k, w in W.items():
            if k in P: P[k].copy_(w.to(P[k].device).view(P[k].shape)); n += 1
        return n
    return q4_model.restore(model, pred=lambda n: n.startswith("model.visual"))
