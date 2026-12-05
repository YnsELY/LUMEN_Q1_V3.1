"""Formic V2 — étape 1 des données : fenêtres brutes (sélection `dev` / confirmation `conf`), conversations existantes,
contextes à faire générer par le professeur, réserves pour les outils simulés, calibration témoin `cal_w`.
Dérivé de formic_inkling/data/build_data_ink.py (sources, analyseurs ToolACE / glaive, entrelacement) ; tokeniseur et gabarit
de Qwen4 (q4_model.load_tokenizer : tokenization_qwen4.py + encoding_qwen4.py du dépôt officiel).
Nouvelles sources (trajectoires réelles d'agents de code, < 5 Go lus en flux) : SWE-Gym/OpenHands-Sampled-Trajectories,
SWE-bench/SWE-smith-trajectories (split `tool`).
Disjonction : plages d'indices disjointes par source (voir RANGES) + filtre de 13 mots de la calibration contre dev/conf.
Sorties dans /workspace/work_v2/data/. Lancer : python -B build_data_v2.py [raw|conv|cal|all]
"""
import os, sys, re, json, ast, random, hashlib, glob, time, traceback
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ThreadPoolExecutor
import torch
from datasets import load_dataset
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_model
SEED = 2468; D = "/workspace/work_v2/data"; os.makedirs(D, exist_ok=True)
L = 2048
tok = q4_model.load_tokenizer()
EOT = 248044                                   # <|endoftext|>
def ids(t): return tok.encode(t, allow_special_tokens=False)
def stream(*a, **k): return load_dataset(*a, streaming=True, **k)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def render(msgs, tools=None, **kw): return tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False, **kw)
def render_s(msgs, tools=None, **kw): return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False, **kw)

# plages d'indices par source : (début, fin) dans l'ordre du flux
RANGES = dict(
    toolace=dict(dev_exist=(0, 500), conf_exist=(500, 1000), dev_gen=(1000, 1400), conf_gen=(1400, 1800), pool=(1800, 2400), cal=(2400, 11000)),
    glaive=dict(dev_exist=(0, 3000), conf_exist=(3000, 6000), dev_gen=(6000, 9000), conf_gen=(9000, 12000), cal=(20000, 60000)),
    openthoughts=dict(dev_gen=(0, 700), conf_gen=(700, 1400), cal=(3000, 30000)),
    openhands=dict(dev_exist=(0, 150), conf_exist=(150, 300), cal=(400, 2400)),
    swesmith=dict(dev_exist=(0, 150), conf_exist=(150, 300), cal=(400, 2400)),
    codeparrot=dict(dev=(0, 6000), conf=(6000, 12000), dev_sim=(12000, 30000), conf_sim=(30000, 48000), cal=(200000, 400000), cal_sim=(100000, 180000)),
    rust=dict(dev=(0, 3000), conf=(3000, 6000), cal=(20000, 60000)),
    pg19=dict(dev=(0, 50), conf=(50, 100)),
)
N = dict(code=12, math=10, encyclopedic=10, multilingual=16, long=4)       # fenêtres brutes par partie (dev, conf)
LONG_W = 12288

RAW = []          # dict(part, domain, source_id, dataset, license, ids)
def add_raw(part, domain, sid, text, ds, lic, n=L, start_eot=False):
    i = ids(text)
    if len(i) < n: return False
    w = ([EOT] + i[:n - 1]) if start_eot else i[:n]
    RAW.append(dict(part=part, domain=domain, source_id=sid, dataset=ds, license=lic, ids=w)); return True

# ================================================================== fenêtres brutes
def raw_code():
    got = {(p, k): 0 for p in ("dev", "conf") for k in ("py", "rs", "c", "js")}
    need = dict(py=4, rs=3, c=3, js=2)
    for j, r in enumerate(stream("codeparrot/codeparrot-clean", split="train")):
        if j >= RANGES["codeparrot"]["conf"][1]: break
        part = "dev" if j < RANGES["codeparrot"]["dev"][1] else "conf"
        if got[(part, "py")] >= need["py"] or len(r["content"]) < 9000: continue
        if add_raw(part, "code", f"codeparrot-clean/{j}", r["content"], "codeparrot/codeparrot-clean", r["license"]): got[(part, "py")] += 1
        if got[("dev", "py")] >= need["py"] and got[("conf", "py")] >= need["py"]: break
    for j, r in enumerate(stream("ammarnasr/the-stack-rust-clean", split="train")):
        if j >= RANGES["rust"]["conf"][1]: break
        part = "dev" if j < RANGES["rust"]["dev"][1] else "conf"
        if got[(part, "rs")] >= need["rs"] or len(r["content"]) < 9000: continue
        if add_raw(part, "code", f"the-stack-rust-clean/{j}", r["content"], "ammarnasr/the-stack-rust-clean", "the-stack (permissive)"): got[(part, "rs")] += 1
        if got[("dev", "rs")] >= need["rs"] and got[("conf", "rs")] >= need["rs"]: break
    # C/C++ et JS : fichiers locaux de l'image ; hash du chemin mod 4 : 0 = dev, 1 = conf, 2 et 3 = calibration
    for ext, key, lic in (((".c", ".cpp", ".h", ".hpp", ".cc"), "c", "local (licences des paquets système)"), ((".js",), "js", "local (licences des paquets)")):
        files = sorted(f for e in ext for f in glob.glob(f"/usr/**/*{e}", recursive=True) if os.path.isfile(f) and os.path.getsize(f) > 12000)
        random.Random(SEED).shuffle(files)
        for f in files:
            h = int(hashlib.sha1(f.encode()).hexdigest(), 16) % 4
            if h > 1: continue
            part = "dev" if h == 0 else "conf"
            if got[(part, key)] >= need[key]: continue
            try: t = open(f, encoding="utf-8").read()
            except Exception: continue
            if add_raw(part, "code", "local:" + f, t, "local", lic): got[(part, key)] += 1
    log("raw code", got)

def raw_math():
    buf = []
    for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for j, r in enumerate(stream("EleutherAI/hendrycks_math", sub, split="test")):
            if j >= 260: break
            buf.append((f"hendrycks_math/{sub}/test/{j}", f"Problem: {r['problem']}\nSolution: {r['solution']}\n\n"))
    random.Random(SEED).shuffle(buf)
    half = len(buf) // 2
    for part, items in (("dev", buf[:half]), ("conf", buf[half:])):
        n = 0; k = 0
        while n < N["math"] and k < len(items):
            t = ""; s0 = k; sids = []
            while len(t) < 9000 and k < len(items): t += items[k][1]; sids.append(items[k][0]); k += 1
            if add_raw(part, "math", "hendrycks_math/test/pack:" + hashlib.sha1("|".join(sids).encode()).hexdigest()[:12], t, "EleutherAI/hendrycks_math:test", "MIT"): n += 1
        log("raw math", part, n)

def raw_wiki():
    langs = ["fr", "fr", "fr", "fr", "de", "es", "it", "pt", "ru", "zh", "ja", "ar", "hi", "ko", "tr", "nl"]
    def one(cfg, domain, per_part):
        got = dict(dev=0, conf=0)
        ds = stream("wikimedia/wikipedia", cfg, split="train").shuffle(seed=SEED, buffer_size=2000)
        for r in ds:
            if got["dev"] >= per_part and got["conf"] >= per_part: break
            if len(r["text"]) < 9000: continue
            part = "dev" if int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 2 == 0 else "conf"
            if got[part] >= per_part: continue
            if add_raw(part, domain, f"wikipedia/{cfg}/{r['id']}", r["text"], f"wikimedia/wikipedia:{cfg}", "CC-BY-SA-3.0 and GFDL"): got[part] += 1
        return cfg, got
    jobs = [("20231101.en", "encyclopedic", N["encyclopedic"])] + [(f"20231101.{lg}", "multilingual", langs.count(lg)) for lg in dict.fromkeys(langs)]
    with ThreadPoolExecutor(8) as ex:
        for cfg, got in ex.map(lambda a: one(*a), jobs): log("raw wiki", cfg, got)

def raw_long():
    got = dict(dev=0, conf=0)
    for j, r in enumerate(stream("emozilla/pg19", split="test")):
        if j >= RANGES["pg19"]["conf"][1]: break
        part = "dev" if j < RANGES["pg19"]["dev"][1] else "conf"
        if got[part] >= N["long"] or len(r["text"]) < 120000: continue
        if add_raw(part, "long", f"pg19/test/{j}", r["text"][20000:], "emozilla/pg19:test", "public domain (Project Gutenberg)", n=LONG_W): got[part] += 1
    log("raw long", got)

# ================================================================== conversations (analyseurs repris de build_data_ink.py)
def parse_toolace_calls(v):
    v = v.strip()
    if not (v.startswith("[") and v.endswith("]")): return None
    def split_calls(s):
        out = []; depth = 0; cur = ""
        for ch in s:
            if ch in "([{": depth += 1
            if ch in ")]}": depth -= 1
            if ch == "," and depth == 0: out.append(cur.strip()); cur = ""
            else: cur += ch
        if cur.strip(): out.append(cur.strip())
        return out
    calls = []
    for p in split_calls(v[1:-1]):
        m = re.match(r"^([^()]+?)\((.*)\)$", p, re.S)
        if not m: return None
        node = ast.parse(f"f({m.group(2)})", mode="eval").body
        args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        if node.args: return None
        calls.append({"type": "function", "function": {"name": m.group(1).strip(), "arguments": args}})
    return calls or None

def toolace_conv(r):
    sysm = r["system"]; k = sysm.index("[", sysm.index("list of functions"))
    fl, _ = json.JSONDecoder().raw_decode(sysm[k:])
    tools = [{"type": "function", "function": f} for f in fl]
    msgs = []
    for m in r["conversations"]:
        if m["from"] == "user": msgs.append({"role": "user", "content": m["value"]})
        elif m["from"] == "assistant":
            calls = parse_toolace_calls(m["value"]) if m["value"].strip().startswith("[") else None
            msgs.append({"role": "assistant", "content": "", "tool_calls": calls} if calls else {"role": "assistant", "content": m["value"]})
        elif m["from"] == "tool": msgs.append({"role": "tool", "content": m["value"]})
        else: raise ValueError
    return msgs, tools

def glaive_conv(r):
    sysm = r["system"]; k = sysm.index("{"); dec = json.JSONDecoder(); tools = []
    while True:
        while k < len(sysm) and sysm[k] != "{": k += 1
        if k >= len(sysm): break
        o, e = dec.raw_decode(sysm[k:]); tools.append({"type": "function", "function": o}); k += e
    if not tools: raise ValueError
    chat_ = r["chat"].replace("<|endoftext|>", "")
    segs = re.split(r"(?:^|\n\n\n)(USER|ASSISTANT|FUNCTION RESPONSE): ", chat_)
    msgs = []
    for role, body in zip(segs[1::2], segs[2::2]):
        body = body.strip()
        if role == "USER": msgs.append({"role": "user", "content": body})
        elif role == "FUNCTION RESPONSE": msgs.append({"role": "tool", "content": body})
        elif body.startswith("<functioncall>"):
            b = body[len("<functioncall>"):].strip()
            name = re.match(r'\{\s*"name":\s*"([^"]+)"', b).group(1)
            a = b[b.index('"arguments":') + len('"arguments":'):].strip()
            assert a.endswith("}"); a = a[:-1].strip()
            if a[0] in "'\"" and a[-1] == a[0]: a = a[1:-1]
            args = json.loads(a)
            if not isinstance(args, dict): raise ValueError
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
        else: msgs.append({"role": "assistant", "content": body})
    if not msgs or msgs[0]["role"] != "user" or not any(m.get("tool_calls") for m in msgs): raise ValueError
    return msgs, tools

def _txt(c):
    if c is None: return ""
    if isinstance(c, str): return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)

def _calls(tcs):
    out = []
    for tc in tcs or []:
        fn = tc["function"]; a = fn["arguments"]
        if isinstance(a, str): a = json.loads(a) if a.strip() else {}
        if not isinstance(a, dict): raise ValueError
        out.append({"id": tc.get("id"), "type": "function", "function": {"name": fn["name"], "arguments": a}})
    return out

def openhands_conv(r):
    msgs = []
    for m in r["messages"]:
        role = m["role"]
        if role in ("system", "user"): msgs.append({"role": role, "content": _txt(m["content"])})
        elif role == "assistant":
            d = {"role": "assistant", "content": _txt(m["content"])}
            if m.get("tool_calls"): d["tool_calls"] = _calls(m["tool_calls"])
            msgs.append(d)
        elif role == "tool": msgs.append({"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": _txt(m["content"])})
        else: raise ValueError(role)
    tools = [{"type": "function", "function": t["function"]} for t in r["tools"]]
    return msgs, tools

SWE_TOOLS = [  # déclarations reconstruites (le jeu SWE-smith ne les fournit pas) : signatures usuelles de SWE-agent
    {"type": "function", "function": {"name": "bash", "description": "runs the given command directly in bash", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute."}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "str_replace_editor", "description": "Custom editing tool for viewing, creating and editing files\n* State is persistent across command calls and discussions with the user\n* If `path` is a file, `view` displays the result of applying `cat -n`. If `path` is a directory, `view` lists non-hidden files and directories up to 2 levels deep\n* The `create` command cannot be used if the specified `path` already exists as a file\n* If a `command` generates a long output, it will be truncated and marked with `<response clipped>`\n* The `undo_edit` command will revert the last edit made to the file at `path`",
      "parameters": {"type": "object", "properties": {"command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"], "description": "The commands to run."}, "path": {"type": "string", "description": "Absolute path to file or directory."},
                     "file_text": {"type": "string", "description": "Required parameter of `create` command, with the content of the file to be created."}, "old_str": {"type": "string", "description": "Required parameter of `str_replace` command containing the string in `path` to replace."},
                     "new_str": {"type": "string", "description": "Optional parameter of `str_replace` command containing the new string. Required parameter of `insert` command containing the string to insert."}, "insert_line": {"type": "integer", "description": "Required parameter of `insert` command."},
                     "view_range": {"type": "array", "items": {"type": "integer"}, "description": "Optional parameter of `view` command when `path` points to a file."}}, "required": ["command", "path"]}}},
    {"type": "function", "function": {"name": "submit", "description": "submits the current file", "parameters": {"type": "object", "properties": {}, "required": []}}}]

def swesmith_conv(r):
    ms = json.loads(r["messages"]); msgs = []
    for m in ms:
        role = m["role"]
        if role in ("system", "user"): msgs.append({"role": role, "content": _txt(m["content"])})
        elif role == "assistant":
            d = {"role": "assistant", "content": _txt(m["content"])}
            if m.get("tool_calls"): d["tool_calls"] = _calls(m["tool_calls"])
            msgs.append(d)
        elif role == "tool":
            cid = (m.get("tool_call_ids") or [None])[0]
            msgs.append({"role": "tool", "tool_call_id": cid, "content": _txt(m["content"])})
        else: raise ValueError(role)
    names = {tc["function"]["name"] for m in msgs for tc in m.get("tool_calls") or []}
    if not names <= {t["function"]["name"] for t in SWE_TOOLS}: raise ValueError("outil inconnu %s" % names)
    return msgs, SWE_TOOLS

def cut(msgs, tools, max_tok, effort, min_tok=0, need_tool=True):
    """Tronque à une frontière de message pour tenir dans max_tok jetons ; None si impossible."""
    lo, hi, best = 2, len(msgs), None
    while lo <= hi:
        mid = (lo + hi) // 2
        try: n = len(render(msgs[:mid], tools, reasoning_effort=effort))
        except Exception: return None
        if n <= max_tok: best = (mid, n); lo = mid + 1
        else: hi = mid - 1
    if best is None or best[1] < min_tok: return None
    m = msgs[:best[0]]
    while m and m[-1]["role"] == "user": m = m[:-1]
    if len(m) < 2 or (need_tool and not any(x["role"] == "tool" for x in m)): return None
    return m

EXIST = []        # conversations existantes : dict(part, domain, subtype, source_id, dataset, messages, tools, effort)
GEN = []          # contextes à générer : dict(part, domain, subtype, source_id, dataset, messages, tools, effort, max_new, sim)
POOL = dict(tools=[], code=dict(dev=[], conf=[], cal=[]), wiki=dict(dev=[], conf=[], cal=[]))
def eff(i): return ("off", "high")[i % 2]
def eff3(i): return ("off", "low", "high")[i % 3]

def conv_toolace():
    R = RANGES["toolace"]; got = dict(dev_exist=0, conf_exist=0, dev_gen=0, conf_gen=0); need = dict(dev_exist=10, conf_exist=10, dev_gen=12, conf_gen=12)
    for j, r in enumerate(stream("Team-ACE/ToolACE", split="train")):
        if j >= R["pool"][1]: break
        try: msgs, tools = toolace_conv(r)
        except Exception: continue
        if R["pool"][0] <= j < R["pool"][1]:
            POOL["tools"].extend(tools); continue
        key = next((k for k in need if R[k][0] <= j < R[k][1]), None)
        if key is None or got[key] >= need[key]: continue
        part = key.split("_")[0]
        if key.endswith("exist"):
            if sum(m["role"] == "tool" for m in msgs) < 2: continue          # sessions à plusieurs appels
            m = cut(msgs, tools, 4096, eff(got[key]))
            if m is None: continue
            EXIST.append(dict(part=part, domain="agentic", subtype="toolace", source_id=f"toolace/{j}", dataset="Team-ACE/ToolACE", messages=m, tools=tools, effort=eff(got[key])))
        else:
            first_user = [m for m in msgs if m["role"] == "user"][:1]
            if not first_user: continue
            # le professeur écrit tous les tours de l'assistant ; les réponses d'outil viennent du jeu si l'appel correspond
            GEN.append(dict(part=part, domain="agentic", subtype="toolace_gen" if got[key] < 8 else "many_tools", source_id=f"toolace/{j}", dataset="Team-ACE/ToolACE",
                            messages=first_user, tools=tools, effort=eff3(got[key]), max_new=384, sim=dict(kind="dataset", ref=msgs)))
        got[key] += 1
    log("conv toolace", got, "réserve d'outils", len(POOL["tools"]))

def conv_glaive():
    R = RANGES["glaive"]; got = dict(dev_exist=0, conf_exist=0, dev_gen=0, conf_gen=0); need = dict(dev_exist=6, conf_exist=6, dev_gen=4, conf_gen=4)
    for j, r in enumerate(stream("glaiveai/glaive-function-calling-v2", split="train")):
        if j >= R["conf_gen"][1] or all(got[k] >= need[k] for k in need): break
        key = next((k for k in need if R[k][0] <= j < R[k][1]), None)
        if key is None or got[key] >= need[key]: continue
        try: msgs, tools = glaive_conv(r)
        except Exception: continue
        part = key.split("_")[0]
        if key.endswith("exist"):
            m = cut(msgs, tools, 4096, eff(got[key]))
            if m is None: continue
            EXIST.append(dict(part=part, domain="agentic", subtype="glaive", source_id=f"glaive/{j}", dataset="glaiveai/glaive-function-calling-v2", messages=m, tools=tools, effort=eff(got[key])))
        else:
            GEN.append(dict(part=part, domain="agentic", subtype="glaive_gen", source_id=f"glaive/{j}", dataset="glaiveai/glaive-function-calling-v2",
                            messages=msgs[:1], tools=tools, effort=eff3(got[key] + 1), max_new=384, sim=dict(kind="dataset", ref=msgs)))
        got[key] += 1
    log("conv glaive", got)

def conv_traj(name, split, conv, key, lic):
    R = RANGES[key]; got = dict(dev=0, conf=0); nlong = dict(dev=0, conf=0)
    for j, r in enumerate(stream(name, split=split)):
        if j >= R["conf_exist"][1] or (got["dev"] >= 12 and got["conf"] >= 12): break
        part = "dev" if j < R["dev_exist"][1] else "conf"
        if got[part] >= 12: continue
        try: msgs, tools = conv(r)
        except Exception: continue
        want_long = nlong[part] < 3
        m = cut(msgs, tools, 16384 if want_long else 8192, eff(got[part]), min_tok=9000 if want_long else 2500)
        if m is None and want_long: m = cut(msgs, tools, 8192, eff(got[part]), min_tok=2500); want_long = False
        if m is None: continue
        if want_long: nlong[part] += 1
        EXIST.append(dict(part=part, domain="agentic", subtype=key + ("_long" if want_long else ""), source_id=f"{key}/{j}", dataset=name, license=lic, messages=m, tools=tools, effort=eff(got[part])))
        got[part] += 1
    log("conv", key, got, "longues", nlong)

def conv_reasoning():
    R = RANGES["openthoughts"]; got = dict(dev=0, conf=0)
    for j, r in enumerate(stream("open-thoughts/OpenThoughts-114k", "default", split="train")):
        if j >= R["conf_gen"][1] or (got["dev"] >= 12 and got["conf"] >= 12): break
        part = "dev" if j < R["dev_gen"][1] else "conf"
        q = r["conversations"][0]["value"]
        if got[part] >= 12 or len(q) > 2500 or j % 37: continue
        GEN.append(dict(part=part, domain="reasoning", subtype="openthoughts", source_id=f"openthoughts/{j}", dataset="open-thoughts/OpenThoughts-114k",
                        messages=[{"role": "user", "content": q}], tools=None, effort=("high", "xhigh", "low")[got[part] % 3], max_new=1536, sim=None))
        got[part] += 1
    log("conv reasoning", got)

def conv_chat():
    got = dict(dev_exist=0, conf_exist=0, dev_gen=0, conf_gen=0)
    for j, r in enumerate(stream("HuggingFaceH4/ultrachat_200k", split="test_sft")):
        if all(v >= (12 if k.endswith("exist") else 8) for k, v in got.items()): break
        part = "dev" if int(r["prompt_id"][:8], 16) % 2 == 0 else "conf"
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        if got[part + "_exist"] < 12 and j % 3 == 0:
            try:
                n = len(render(msgs, None, reasoning_effort=eff(got[part + "_exist"])))
            except Exception: continue
            if n < 900 or n > 4096: continue
            EXIST.append(dict(part=part, domain="conversation", subtype="ultrachat", source_id=f"ultrachat/test_sft/{r['prompt_id']}", dataset="HuggingFaceH4/ultrachat_200k", messages=msgs, tools=None, effort=eff(got[part + "_exist"])))
            got[part + "_exist"] += 1
        elif got[part + "_gen"] < 8 and j % 3 == 1 and len(msgs[0]["content"]) < 2500:
            GEN.append(dict(part=part, domain="conversation", subtype="ultrachat_gen", source_id=f"ultrachat/test_sft/{r['prompt_id']}", dataset="HuggingFaceH4/ultrachat_200k",
                            messages=msgs[:1], tools=None, effort=eff3(got[part + "_gen"]), max_new=768, sim=None))
            got[part + "_gen"] += 1
    log("conv chat", got)

def pools():
    """Réserves pour les outils simulés : fichiers Python réels (dépôt virtuel) et articles Wikipedia (recherche simulée)."""
    R = RANGES["codeparrot"]; want = dict(dev=220, conf=220, cal=900)
    for j, r in enumerate(stream("codeparrot/codeparrot-clean", split="train")):
        if j >= R["cal_sim"][1]: break
        part = "dev" if R["dev_sim"][0] <= j < R["dev_sim"][1] else "conf" if R["conf_sim"][0] <= j < R["conf_sim"][1] else "cal" if R["cal_sim"][0] <= j < R["cal_sim"][1] else None
        if part is None or len(POOL["code"][part]) >= want[part]: continue
        if not (1500 <= len(r["content"]) <= 30000) or r["line_max"] > 200: continue
        POOL["code"][part].append(dict(source_id=f"codeparrot-clean/{j}", repo=r["repo_name"], path=r["path"], content=r["content"], license=r["license"]))
    ds = stream("wikimedia/wikipedia", "20231101.en", split="train").shuffle(seed=SEED + 7, buffer_size=3000)
    wantw = dict(dev=160, conf=160, cal=700)
    for r in ds:
        if all(len(POOL["wiki"][p]) >= wantw[p] for p in wantw): break
        if not (4000 <= len(r["text"]) <= 60000): continue
        h = int(hashlib.sha1(("pool" + r["id"]).encode()).hexdigest(), 16) % 10
        part = "dev" if h == 0 else "conf" if h == 1 else "cal"
        if len(POOL["wiki"][part]) >= wantw[part]: continue
        POOL["wiki"][part].append(dict(source_id=f"wikipedia/20231101.en/{r['id']}", title=r["title"], url=r["url"], text=r["text"]))
    log("réserves code", {k: len(v) for k, v in POOL["code"].items()}, "wiki", {k: len(v) for k, v in POOL["wiki"].items()})

# ================================================================== calibration témoin (à la V1.5, gabarit Qwen4)
CAL_COMP = dict(chat=0.35, code=0.20, prose=0.15, multi=0.15, math=0.10, web=0.05)
N_CAL = int(os.environ.get("N_CAL", 640))
CAL = {k: [] for k in CAL_COMP}
EV_G = set(); EV_IDS = set(); BOILER = set()
def words(t): return re.findall(r"\w+", t.lower())
def grams(t, n=13):
    w = words(t); return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}
def clash(sid, t):
    if sid in EV_IDS: return True
    return bool((grams(t) & EV_G) - BOILER)
def need(dom): return int(round(N_CAL * CAL_COMP[dom]))
def cal_raw(dom, sid, text, ds, lic, bot):
    if clash(sid, text[:40000]): return False
    i = ids(text)
    if len(i) < L - 1: return False
    CAL[dom].append((sid, ([EOT] + i[:L - 1]) if bot else i[:L], ds, lic)); return True

def cal_wiki():
    got = 0
    ds = stream("wikimedia/wikipedia", "20231101.en", split="train").shuffle(seed=SEED + 1, buffer_size=3000).skip(4000)
    for r in ds:
        if got >= need("prose"): break
        if len(r["text"]) < 9000: continue
        if cal_raw("prose", f"wikipedia/20231101.en/{r['id']}", r["text"], "wikimedia/wikipedia:20231101.en", "CC-BY-SA-3.0 and GFDL", got % 2 == 0): got += 1
    langs = ["fr", "de", "es", "ru", "zh", "ja", "ar"]; per = -(-need("multi") // len(langs))
    def one(lg):
        g = 0; out = []
        ds = stream("wikimedia/wikipedia", f"20231101.{lg}", split="train").shuffle(seed=SEED + 1, buffer_size=2000).skip(3000)
        for r in ds:
            if g >= per: break
            if len(r["text"]) < 6000: continue
            sid = f"wikipedia/20231101.{lg}/{r['id']}"
            if clash(sid, r["text"][:40000]): continue
            i = ids(r["text"])
            if len(i) < L - 1: continue
            out.append((sid, ([EOT] + i[:L - 1]) if g % 2 == 0 else i[:L], f"wikimedia/wikipedia:20231101.{lg}", "CC-BY-SA-3.0 and GFDL")); g += 1
        return out
    with ThreadPoolExecutor(7) as ex:
        for out in ex.map(one, langs): CAL["multi"].extend(out)
    CAL["multi"] = CAL["multi"][:need("multi")]
    log("cal prose", len(CAL["prose"]), "multi", len(CAL["multi"]))

def cal_web():
    g = 0
    for j, r in enumerate(stream("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train").skip(30000)):
        if g >= need("web"): break
        if len(r["text"]) < 9000: continue
        if cal_raw("web", f"fineweb-edu/{r['id']}", r["text"], "HuggingFaceFW/fineweb-edu:sample-10BT", "ODC-BY", g % 2 == 0): g += 1
    log("cal web", g)

def pack_units(units, dom, n, ds, lic):
    """concatène des unités (listes de jetons déjà rendues) jusqu'à 2048 jetons."""
    cur = []; srcs = []; made = 0
    for sid, text, i in units:
        if made >= n: break
        if clash(sid, text): continue
        cur += i; srcs.append(sid)
        if len(cur) >= L:
            CAL[dom].append(("|".join(srcs[:4]) + ("|+%d" % (len(srcs) - 4) if len(srcs) > 4 else ""), cur[:L], ds, lic)); made += 1
            cur = []; srcs = []
    return made

def cal_math():
    def units():
        for j, r in enumerate(stream("meta-math/MetaMathQA", split="train").shuffle(seed=SEED, buffer_size=20000)):
            t = f"Problem: {r['query']}\nSolution: {r['response']}\n\n"; yield f"metamathqa/{j}", t, ids(t)
    log("cal math", pack_units(units(), "math", need("math"), "meta-math/MetaMathQA", "MIT"))

def _msgtext(msgs): return "\n".join(_txt(m.get("content")) + " " + _txt(m.get("reasoning_content")) for m in msgs)

def cal_chat():
    n = need("chat"); parts = dict(ultra=0.25, toolace=0.20, glaive=0.13, ot=0.21, gr=0.21)
    def ultra():
        for j, r in enumerate(stream("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=SEED, buffer_size=5000)):
            try:
                m = [{"role": x["role"], "content": x["content"]} for x in r["messages"]]
                yield f"ultrachat/{r['prompt_id']}", _msgtext(m), render(m, None, reasoning_effort=eff(j))
            except Exception: continue
    def toolace():
        for j, r in enumerate(stream("Team-ACE/ToolACE", split="train")):
            if j < RANGES["toolace"]["cal"][0]: continue
            try:
                msgs, tools = toolace_conv(r)
                if not any(m.get("tool_calls") for m in msgs): continue
                yield f"toolace/{j}", _msgtext(msgs), render(msgs, tools, reasoning_effort=eff(j))
            except Exception: continue
    def glaive():
        for j, r in enumerate(stream("glaiveai/glaive-function-calling-v2", split="train")):
            if j < RANGES["glaive"]["cal"][0]: continue
            try:
                msgs, tools = glaive_conv(r); yield f"glaive/{j}", _msgtext(msgs), render(msgs, tools, reasoning_effort=eff(j))
            except Exception: continue
    def rr(q, th, ans, j):
        m = [{"role": "user", "content": q}, {"role": "assistant", "content": ans.strip(), "reasoning_content": th.strip()}]
        return _msgtext(m), render(m, None, reasoning_effort=("high", "low", "xhigh")[j % 3])
    def ot():
        for j, r in enumerate(stream("open-thoughts/OpenThoughts-114k", "default", split="train")):
            if j < RANGES["openthoughts"]["cal"][0]: continue
            try:
                q = r["conversations"][0]["value"]; a = r["conversations"][1]["value"]
                m = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", a, re.S)
                if not m or len(m.group(1)) + len(m.group(2)) > 11000: continue
                t, i = rr(q, m.group(1), m.group(2), j); yield f"openthoughts/{j}", t, i
            except Exception: continue
    def gr():
        for j, r in enumerate(stream("glaiveai/reasoning-v1-20m", split="train")):
            if j < 3000: continue
            try:
                a = r["response"]
                if not a.lstrip().startswith("<think>") or "</think>" not in a: continue
                th, ans = a.split("</think>", 1); th = th.split("<think>", 1)[1]
                if not ans.strip(): continue
                t, i = rr(r["prompt"], th, ans, j); yield f"glaive-reasoning/{j}", t, i
            except Exception: continue
    srcs = dict(ultra=(ultra, "HuggingFaceH4/ultrachat_200k", "MIT"), toolace=(toolace, "Team-ACE/ToolACE", "apache-2.0"),
                glaive=(glaive, "glaiveai/glaive-function-calling-v2", "apache-2.0"), ot=(ot, "open-thoughts/OpenThoughts-114k", "apache-2.0"),
                gr=(gr, "glaiveai/reasoning-v1-20m", "apache-2.0"))
    def one(k):
        f, ds, lic = srcs[k]; return k, pack_units(f(), "chat", int(round(n * parts[k])), ds, lic)
    with ThreadPoolExecutor(5) as ex:
        for res in ex.map(one, list(srcs)): log("cal chat", res)

def cal_code():
    n = need("code"); per = n // 4; got = dict(py=0, rs=0, c=0, js=0)
    for j, r in enumerate(stream("codeparrot/codeparrot-clean", split="train").skip(RANGES["codeparrot"]["cal"][0])):
        if got["py"] >= per: break
        if len(r["content"]) < 12000: continue
        if cal_raw("code", f"codeparrot-clean/{RANGES['codeparrot']['cal'][0] + j}", r["content"], "codeparrot/codeparrot-clean", r["license"], got["py"] % 2 == 0): got["py"] += 1
    for j, r in enumerate(stream("ammarnasr/the-stack-rust-clean", split="train").skip(RANGES["rust"]["cal"][0])):
        if got["rs"] >= per: break
        if len(r["content"]) < 12000: continue
        if cal_raw("code", f"the-stack-rust-clean/{RANGES['rust']['cal'][0] + j}", r["content"], "ammarnasr/the-stack-rust-clean", "the-stack (permissive)", got["rs"] % 2 == 0): got["rs"] += 1
    for ext, key in (((".c", ".cpp", ".h", ".hpp", ".cc", ".py"), "c"), ((".js", ".ts"), "js")):
        files = sorted(f for e in ext for f in glob.glob(f"/usr/**/*{e}", recursive=True) if os.path.isfile(f) and os.path.getsize(f) > 12000)
        files = [f for f in files if int(hashlib.sha1(f.encode()).hexdigest(), 16) % 4 > 1]
        random.Random(SEED).shuffle(files)
        lim = per if key == "c" else n - per * 3
        for f in files:
            if got[key] >= lim: break
            try: t = open(f, encoding="utf-8").read()
            except Exception: continue
            if cal_raw("code", "local:" + f, t, "local", "local (licences des paquets)", got[key] % 2 == 0): got[key] += 1
    log("cal code", got)

def run(jobs, workers):
    with ThreadPoolExecutor(workers) as ex:
        fs = [ex.submit(j) for j in jobs]
        for f in fs:
            try: f.result()
            except Exception: traceback.print_exc()

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("all", "raw"):
        run([raw_code, raw_math, raw_wiki, raw_long], 4)
        with open(f"{D}/raw_windows.jsonl", "w") as f:
            for r in RAW: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = {}
        for r in RAW: c[(r["part"], r["domain"])] = c.get((r["part"], r["domain"]), 0) + 1
        log("RAW", len(RAW), sorted(c.items()))
    if stage in ("all", "conv"):
        run([conv_toolace, conv_glaive, lambda: conv_traj("SWE-Gym/OpenHands-Sampled-Trajectories", "train.raw", openhands_conv, "openhands", "MIT (fiche du jeu)"),
             lambda: conv_traj("SWE-bench/SWE-smith-trajectories", "tool", swesmith_conv, "swesmith", "MIT (fiche du jeu)"), conv_reasoning, conv_chat, pools], 7)
        with open(f"{D}/conv_existing.jsonl", "w") as f:
            for r in EXIST: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(f"{D}/gen_contexts.jsonl", "w") as f:
            for r in GEN: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(POOL, open(f"{D}/pools.json", "w"), ensure_ascii=False)
        c = {}
        for r in EXIST: c[("exist", r["part"], r["domain"], r["subtype"])] = c.get(("exist", r["part"], r["domain"], r["subtype"]), 0) + 1
        for r in GEN: c[("gen", r["part"], r["domain"], r["subtype"])] = c.get(("gen", r["part"], r["domain"], r["subtype"]), 0) + 1
        log("CONV", sorted(c.items()))
    if stage in ("all", "cal"):
        RAW = [json.loads(l) for l in open(f"{D}/raw_windows.jsonl")]
        EXIST = [json.loads(l) for l in open(f"{D}/conv_existing.jsonl")]; GEN = [json.loads(l) for l in open(f"{D}/gen_contexts.jsonl")]
        for r in RAW: EV_G.update(grams(tok.decode(r["ids"]))); EV_IDS.add(r["source_id"])
        for r in EXIST + GEN:
            EV_IDS.add(r["source_id"]); EV_G.update(grams(_msgtext(r["messages"])))
            if r.get("sim") and r["sim"].get("ref"): EV_G.update(grams(_msgtext(r["sim"]["ref"])))
        log("empreintes dev/conf :", len(EV_G), "13-grammes,", len(EV_IDS), "identifiants")
        run([cal_wiki, cal_web, cal_math, cal_chat, cal_code], 5)
        rng = random.Random(SEED)
        for k in CAL: rng.shuffle(CAL[k])
        tot = sum(len(v) for v in CAL.values()); pos = {k: 0 for k in CAL}; order = []
        for t in range(tot):
            k = min(CAL, key=lambda k: (pos[k] + 0.5) / max(len(CAL[k]), 1e-9) if pos[k] < len(CAL[k]) else 9e9)
            order.append((k,) + CAL[k][pos[k]]); pos[k] += 1
        X = torch.tensor([o[2] for o in order], dtype=torch.int32)
        CN = os.environ.get("CAL_NAME", "cal_w")
        torch.save(X, f"{D}/{CN}.pt")
        meta = dict(n_docs=len(order), tokens=int(X.numel()), doc_len=L, composition_target=CAL_COMP, seed=SEED,
                    composition_real={k: len(v) / tot for k, v in CAL.items()}, counts={k: len(v) for k, v in CAL.items()},
                    docs=[dict(domain=o[0], source_id=o[1], dataset=o[3], license=o[4]) for o in order])
        json.dump(meta, open(f"{D}/{CN}_meta.json", "w"), ensure_ascii=False, indent=0)
        log("CAL", tuple(X.shape), meta["counts"])
