"""Formic V2 — sessions d'agent générées par le professeur BF16 avec des outils simulés (nouveau fichier ; l'idée des réponses
générées par le professeur vient de formic_inkling/jobs/002_teacher_gen.py et 002b_teacher_gen_more.py).

Le modèle écrit lui-même son raisonnement, ses réponses et ses appels d'outil (génération gloutonne, gabarit officiel Qwen4).
Les réponses d'outil viennent :
  * du jeu de données d'origine quand l'appel du modèle porte le même nom de fonction que l'appel de référence (`dataset`) ;
  * d'un dépôt de code virtuel fait de vrais fichiers (`code`) : list_directory, read_file, search_code, run_command ;
  * d'une recherche simulée sur de vrais articles Wikipedia (`search`) : web_search, fetch_page.
Les arguments des appels sont conservés sous forme de texte exact (pas de conversion JSON) pour que le rendu de l'historique
redonne exactement les jetons écrits par le modèle.
"""
import os, re, json, random, time, fnmatch
import torch

THINK_O, THINK_C, TC_O, TC_C, IM_END, EOT = 248068, 248069, 248058, 248059, 248046, 248044
_CALL_RE = re.compile(r"\n?<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n?", re.S)
_ARG_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.S)

CODE_TOOLS = [
    {"type": "function", "function": {"name": "list_directory", "description": "List the files and sub-directories of a directory in the repository.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Absolute path of the directory."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the repository. Returns the content with line numbers (like `cat -n`). Use start_line / end_line to read a range.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Absolute path of the file."}, "start_line": {"type": "integer", "description": "First line to return (1-indexed)."}, "end_line": {"type": "integer", "description": "Last line to return (inclusive)."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search the repository for a regular expression (like `grep -rn`). Returns matching lines as path:line:text.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string", "description": "Regular expression to search for."}, "path": {"type": "string", "description": "Optional directory or file to restrict the search to."}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the repository root and return its combined stdout/stderr. Supported: ls, cat, head, tail, wc, grep, find.", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command line to run."}}, "required": ["command"]}}},
]
SEARCH_TOOLS = [
    {"type": "function", "function": {"name": "web_search", "description": "Search the web. Returns a JSON list of results with title, url and snippet.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query."}, "max_results": {"type": "integer", "description": "Maximum number of results (default 5)."}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "fetch_page", "description": "Fetch a web page and return its main text content as JSON.", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "URL of the page to fetch."}}, "required": ["url"]}}},
]
CODE_SYS = "You are a coding assistant working inside a sandboxed copy of a repository. Inspect the code with the tools before you answer; do not guess file contents. Keep answers focused."
SEARCH_SYS = "You are a research assistant. Use the web tools to find and read sources before answering, and cite the URLs you relied on."


# ------------------------------------------------------------------------------------------------ analyse des sorties
def parse_new(tok, new, thinking_prefilled_off):
    """new : jetons générés (après l'amorce). -> dict(reasoning, content, calls [(name, {k: v_str})], complete, raw)."""
    ids = list(new); complete = False
    if IM_END in ids: ids = ids[:ids.index(IM_END)]; complete = True
    elif EOT in ids: ids = ids[:ids.index(EOT)]; complete = True
    reasoning = ""
    if not thinking_prefilled_off:
        if THINK_C in ids:
            k = ids.index(THINK_C); reasoning = tok.decode(ids[:k]); ids = ids[k + 1:]
        else:
            return dict(reasoning=tok.decode(ids), content="", calls=[], complete=False, truncated="think")
    first = ids.index(TC_O) if TC_O in ids else len(ids)
    content = tok.decode(ids[:first]); calls = []; pos = first; trunc = None
    while pos < len(ids):
        if TC_C not in ids[pos + 1:]: trunc = "tool_call"; break
        close = ids.index(TC_C, pos + 1)
        m = _CALL_RE.fullmatch(tok.decode(ids[pos + 1:close]))
        if m is None: trunc = "tool_call_markup"; break
        args = {a.group("key"): a.group("value") for a in _ARG_RE.finditer(m.group("body"))}
        calls.append((m.group("name").strip(), args))
        pos = next((i for i in range(close + 1, len(ids)) if ids[i] == TC_O), len(ids))
    return dict(reasoning=reasoning, content=content, calls=calls, complete=complete and trunc is None, truncated=trunc)


def _val(v, kind=str, default=None):
    try:
        if kind is int: return int(float(str(v).strip()))
        return str(v)
    except Exception: return default


# ------------------------------------------------------------------------------------------------ outils simulés
class CodeEnv:
    def __init__(self, files, root):
        self.root = root.rstrip("/"); self.files = {}
        for f in files:
            p = self.root + "/" + f["path"].lstrip("/")
            if p not in self.files: self.files[p] = f["content"]
    def _norm(self, p):
        p = (p or self.root).strip().strip('"').strip("'")
        if not p.startswith("/"): p = self.root + "/" + p.lstrip("./")
        return re.sub(r"/+", "/", p).rstrip("/") or "/"
    def _ls(self, p):
        p = self._norm(p)
        if p in self.files: return p.split("/")[-1]
        kids = sorted({f[len(p) + 1:].split("/")[0] + ("/" if "/" in f[len(p) + 1:] else "") for f in self.files if f.startswith(p + "/")})
        return "\n".join(kids) if kids else f"ls: cannot access '{p}': No such file or directory"
    def _read(self, p, a=None, b=None, numbered=True, cap=420):
        p = self._norm(p)
        if p not in self.files:
            return f"Error: file not found: {p}" if not any(f.startswith(p + "/") for f in self.files) else f"Error: {p} is a directory"
        lines = self.files[p].split("\n"); n = len(lines)
        a = max(1, a or 1); b = min(n, b or n); sel = lines[a - 1:b]; more = ""
        if len(sel) > cap: more = f"\n... ({len(sel) - cap} more lines not shown; use start_line/end_line to read them)"; sel = sel[:cap]
        if numbered: return "\n".join("%6d\t%s" % (a + i, l) for i, l in enumerate(sel)) + more
        return "\n".join(sel) + more
    def _grep(self, pat, p=None, cap=60):
        base = self._norm(p) if p else self.root; out = []
        try: rx = re.compile(pat)
        except re.error: rx = re.compile(re.escape(pat))
        for f in sorted(self.files):
            if not (f == base or f.startswith(base + "/")): continue
            for i, l in enumerate(self.files[f].split("\n")):
                if rx.search(l):
                    out.append(f"{f}:{i + 1}:{l[:240]}")
                    if len(out) >= cap: return "\n".join(out) + f"\n... (more than {cap} matches, output truncated)"
        return "\n".join(out) if out else "(no matches)"
    def _find(self, cmd):
        m = re.search(r"-name\s+[\"']?([^\"'\s]+)", cmd); pat = m.group(1) if m else "*"
        r = [f for f in sorted(self.files) if fnmatch.fnmatch(f.split("/")[-1], pat)]
        return "\n".join(r) if r else ""
    def call(self, name, a):
        try:
            if name == "list_directory": return self._ls(a.get("path"))
            if name == "read_file": return self._read(a.get("path", ""), _val(a.get("start_line"), int), _val(a.get("end_line"), int))
            if name == "search_code": return self._grep(a.get("pattern", ""), a.get("path"))
            if name == "run_command":
                c = (a.get("command") or "").strip(); c1 = c.split("|")[0].strip(); t = c1.split()
                if not t: return "(empty command)"
                if t[0] == "ls": return self._ls(next((x for x in t[1:] if not x.startswith("-")), None))
                if t[0] == "cat": return self._read(t[-1], numbered="-n" in t)
                if t[0] in ("head", "tail"):
                    n = 10; m = re.search(r"-n?\s*(\d+)", c1); n = int(m.group(1)) if m else n; p = self._norm(t[-1])
                    if p not in self.files: return f"{t[0]}: cannot open '{t[-1]}' for reading: No such file or directory"
                    ls = self.files[p].split("\n"); return "\n".join(ls[:n] if t[0] == "head" else ls[-n:])
                if t[0] == "wc":
                    p = self._norm(t[-1]); return f"{self.files[p].count(chr(10))} {t[-1]}" if p in self.files else f"wc: {t[-1]}: No such file or directory"
                if t[0] in ("grep", "rg", "egrep"):
                    args = [x for x in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", c1)[1:] if not x.startswith("-")]
                    if not args: return "usage: grep [OPTION]... PATTERNS [FILE]..."
                    return self._grep(args[0].strip("\"'"), args[1] if len(args) > 1 else None)
                if t[0] == "find": return self._find(c1)
                if t[0] == "pwd": return self.root
                return f"bash: {t[0]}: command not available in this sandbox (supported: ls, cat, head, tail, wc, grep, find)"
            return f"Error: unknown tool '{name}'"
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"


class SearchEnv:
    def __init__(self, articles): self.arts = articles
    def call(self, name, a):
        if name == "web_search":
            q = set(re.findall(r"\w+", (a.get("query") or "").lower())); k = _val(a.get("max_results"), int, 5) or 5
            sc = []
            for art in self.arts:
                tw = set(re.findall(r"\w+", art["title"].lower())); bw = set(re.findall(r"\w+", art["text"][:3000].lower()))
                s = 3 * len(q & tw) + len(q & bw)
                if s > 0: sc.append((s, art))
            sc.sort(key=lambda x: -x[0])
            res = [{"title": art["title"], "url": art["url"], "snippet": re.sub(r"\s+", " ", art["text"][:320])} for _, art in sc[:max(1, min(k, 8))]]
            return json.dumps({"query": a.get("query"), "results": res}, ensure_ascii=False, indent=1)
        if name == "fetch_page":
            u = (a.get("url") or "").strip()
            for art in self.arts:
                if art["url"] == u or art["url"].split("/wiki/")[-1] == u.split("/wiki/")[-1]:
                    return json.dumps({"url": art["url"], "title": art["title"], "content": art["text"][:9000]}, ensure_ascii=False)
            return json.dumps({"url": u, "error": "404 Not Found"})
        return json.dumps({"error": f"unknown tool '{name}'"})


class DatasetEnv:
    """Réponses d'outil tirées de la conversation de référence quand le nom de la fonction appelée correspond."""
    def __init__(self, ref):
        self.pairs = []; self.users = []; last_calls = []; seen_first_user = False
        for m in ref:
            if m["role"] == "assistant" and m.get("tool_calls"): last_calls = [tc["function"]["name"] for tc in m["tool_calls"]]
            elif m["role"] == "tool":
                self.pairs.append([last_calls[0] if last_calls else None, m["content"], False]); last_calls = last_calls[1:]
            elif m["role"] == "user":
                if seen_first_user: self.users.append(m["content"])
                seen_first_user = True
    def call(self, name, a):
        for p in self.pairs:
            if not p[2] and p[0] == name: p[2] = True; return p[1]
        for p in self.pairs:
            if p[0] == name: return p[1]
        return json.dumps({"error": "Request failed: the service returned no data for these parameters."})
    def next_user(self): return self.users.pop(0) if self.users else None


# ------------------------------------------------------------------------------------------------ construction des sessions
def _funcs(src): return [m for m in re.findall(r"^\s*def ([A-Za-z_][A-Za-z0-9_]{4,})\(", src, re.M) if not m.startswith("__")]

def make_code_session(rng, pool, k, long=False, effort="off"):
    files = rng.sample(pool, 10 if long else rng.randint(5, 8))
    repo = re.sub(r"[^A-Za-z0-9_.-]", "_", files[0]["repo"].split("/")[-1]) or "project"; root = "/workspace/" + repo
    env = CodeEnv(files, root); paths = sorted(env.files); main = rng.choice(paths); fn = _funcs(env.files[main]); f0 = rng.choice(fn) if fn else None
    if long:
        big = sorted(paths, key=lambda p: -len(env.files[p]))[:rng.randint(4, 5)]
        task = ("I need a careful architecture review of the code in %s. Read each of these files completely, one tool call per file, before writing anything:\n%s\n"
                "Then describe what each module does, how they depend on each other, and list the three riskiest pieces of code with file and line references." % (root, "\n".join("- " + p for p in big)))
    else:
        t = k % 5
        if t == 0 and f0: task = f"I'm new to the codebase in {root}. Find where `{f0}` is defined, read the code and explain step by step what it does. Mention which other functions or classes of the repository it relies on."
        elif t == 1: task = f"Please review the file `{main}` for potential bugs and edge cases. Read it first, then give me a prioritized list of issues with line numbers."
        elif t == 2 and f0: task = f"Search the repository at {root} for every place where `{f0}` is used and tell me which files would be affected if we renamed it. Show the matching lines."
        elif t == 3: task = f"Give me an overview of the repository at {root}: list its structure, open the two source files that look most important and summarize what the project does."
        else: task = f"We need unit tests for the code in `{main}`. Inspect the implementation and write pytest tests covering normal and edge cases" + (f", in particular for `{f0}`." if f0 else ".")
    msgs = ([{"role": "system", "content": CODE_SYS}] if k % 4 else []) + [{"role": "user", "content": task}]
    return dict(messages=msgs, tools=CODE_TOOLS, effort=effort, env=env, kind="code", sources=[f["source_id"] for f in files], max_rounds=8 if long else 6, max_new=640)

def make_search_session(rng, pool, k, effort="off"):
    arts = rng.sample(pool, 40); a, b = arts[0], arts[1]; env = SearchEnv(arts); t = k % 3
    if t == 0: task = f"Use the web tools to research \"{a['title']}\". Give me a concise briefing with the key facts, dates and figures, and cite the pages you used."
    elif t == 1: task = f"I need to compare \"{a['title']}\" and \"{b['title']}\". Search for both, read the relevant pages, then give me a comparison table and a short conclusion with sources."
    else: task = f"Find out what \"{a['title']}\" is known for and quote, word for word, the sentence of the page that best supports your answer."
    msgs = ([{"role": "system", "content": SEARCH_SYS}] if k % 3 else []) + [{"role": "user", "content": task}]
    return dict(messages=msgs, tools=SEARCH_TOOLS, effort=effort, env=env, kind="search", sources=[x["source_id"] for x in arts[:2]], max_rounds=5, max_new=640)


# ------------------------------------------------------------------------------------------------ génération
@torch.no_grad()
def generate(model, tok, prompts, max_new, budget=1.2e8, max_bs=24, log=None):
    """Génération gloutonne par lots (remplissage à gauche). prompts : listes d'identifiants. Retourne les jetons générés.
    budget : lot × T² ; mesuré le 04/12 : l'attention SDPA masquée coûte ~107 octets par élément (lot × T²) en BF16."""
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i])); out = [None] * len(prompts); i = 0
    while i < len(order):
        T = len(prompts[order[i]]); bs = max(1, min(max_bs, int(budget / (T * T))))
        idx = order[i:i + bs]; i += len(idx)
        x = torch.full((len(idx), T), EOT, dtype=torch.long); am = torch.zeros((len(idx), T), dtype=torch.long)
        for r, j in enumerate(idx):
            p = prompts[j]; x[r, T - len(p):] = torch.tensor(p); am[r, T - len(p):] = 1
        t = time.time()
        o = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new, do_sample=False, pad_token_id=EOT, eos_token_id=[IM_END, EOT])
        for r, j in enumerate(idx): out[j] = o[r, T:].tolist()
        if log: log("    lot de %d (T=%d) : %d pas en %.0fs" % (len(idx), T, o.shape[1] - T, time.time() - t))
        del o; torch.cuda.empty_cache()
    return out


def run_sessions(model, tok, sessions, log=print):
    """Boucle d'agent : le professeur écrit, les outils simulés répondent. Modifie les sessions en place."""
    for s in sessions: s.setdefault("done", False); s.setdefault("rounds", 0); s.setdefault("truncated", None); s.setdefault("gen_tokens", 0)
    rnd = 0
    while True:
        act = [s for s in sessions if not s["done"]]
        if not act: break
        t0 = time.time()
        prompts = [tok.apply_chat_template(s["messages"], tools=s["tools"], add_generation_prompt=True, tokenize=True, reasoning_effort=s["effort"]) for s in act]
        by = {}
        for s, p in zip(act, prompts): by.setdefault(s.get("max_new", 512), []).append((s, p))
        for mx, items in by.items():
            outs = generate(model, tok, [p for _, p in items], mx, log=log)
            for (s, p), new in zip(items, outs):
                r = parse_new(tok, new, s["effort"] == "off"); s["rounds"] += 1; s["gen_tokens"] += len(new)
                m = {"role": "assistant", "content": r["content"]}
                if r["reasoning"]: m["reasoning_content"] = r["reasoning"]
                if r["calls"]: m["tool_calls"] = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in r["calls"]]
                s["messages"].append(m)
                if not r["complete"]: s["done"] = True; s["truncated"] = r["truncated"] or "max_new"; continue
                if r["calls"]:
                    for n, a in r["calls"]: s["messages"].append({"role": "tool", "content": s["env"].call(n, a) if s.get("env") is not None else "{}"})
                    if s["rounds"] >= s["max_rounds"]: s["done"] = True
                    elif len(p) + len(new) > s.get("max_ctx", 10500): s["done"] = True
                else:
                    nu = s["env"].next_user() if isinstance(s.get("env"), DatasetEnv) and s["rounds"] < s["max_rounds"] else None
                    if nu: s["messages"].append({"role": "user", "content": nu})
                    else: s["done"] = True
        rnd += 1
        log("  tour %d : %d sessions actives, %.0fs" % (rnd, len(act), time.time() - t0))
    return sessions
