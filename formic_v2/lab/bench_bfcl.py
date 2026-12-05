"""Formic V2 — adaptateur BFCL v4 (Berkeley Function Calling Leaderboard), catégories à un tour. Nouveau fichier (5 décembre 2026).
Données et vérificateur : dépôt ShishirPatil/gorilla, révision 6ea57973 (berkeley-function-call-leaderboard/bfcl_eval), lus avant usage.
Ce qui vient du dépôt officiel : les questions, les réponses attendues, le prétraitement des descriptions de fonctions (copié de
bfcl_eval/utils.py et model_handler/utils.py) et le vérificateur AST (importé tel quel).
Ce qui est propre à ce fichier : l'invite est le gabarit de conversation officiel de Qwen4 avec `tools=` (mode appel de fonction
natif, réflexion désactivée) ; les appels sont lus dans le balisage natif de Qwen4 (<function=…><parameter=…>), et les valeurs des
paramètres non textuels sont converties par json.loads d'après le type déclaré. Qwen4 n'a pas d'adaptateur dans BFCL : les scores
ne sont donc pas ceux du classement public, ils servent à comparer deux modèles passés à l'identique."""
import os, sys, json, copy, types
BF = "/workspace/work_v2/bench/bfcl_src/berkeley-function-call-leaderboard"
NOCALL = 160      # une réponse qui n'a ouvert aucun appel d'outil dans ses 160 premiers jetons est arrêtée et comptée « sans appel »
CATS = ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple", "irrelevance",
        "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]
GORILLA_TO_OPENAPI = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean", "bool": "boolean",
                      "array": "array", "list": "array", "dict": "object", "object": "object", "tuple": "array", "any": "string", "byte": "integer",
                      "short": "integer", "long": "integer", "double": "number", "char": "string", "ArrayList": "array", "Array": "array",
                      "HashMap": "object", "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string", "String": "string", "Bigint": "integer"}


def is_java(c): return "java" in c and "javascript" not in c
def is_js(c): return "javascript" in c
def relevance_only(c): return "irrelevance" in c or "relevance" in c


def load(cat):
    q = [json.loads(l) for l in open(f"{BF}/bfcl_eval/data/BFCL_v4_{cat}.json")]
    p = f"{BF}/bfcl_eval/data/possible_answer/BFCL_v4_{cat}.json"
    a = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(p)} if os.path.exists(p) else {}
    return q, a


def lang_preprocess(function, cat):
    """Copie de bfcl_eval/utils.py::_func_doc_language_specific_pre_processing (révision 6ea57973)."""
    function = copy.deepcopy(function)
    hint = " Note that the provided function is in Java 8 SDK syntax." if is_java(cat) else " Note that the provided function is in JavaScript syntax." if is_js(cat) else " Note that the provided function is in Python 3 syntax."
    for item in function:
        item["description"] = item["description"] + hint
        properties = item["parameters"]["properties"]
        if is_java(cat):
            for key, value in properties.items():
                if value["type"] == "any": properties[key]["description"] += " This parameter can be of any type of Java object in string representation."
                else: value["description"] += f" This is Java {value['type']} type parameter in string representation."
                if value["type"] == "ArrayList" or value["type"] == "Array":
                    value["description"] += f" The list elements are of type {value['items']['type']}; they are not in string representation."
                    del value["items"]
                value["type"] = "string"
        elif is_js(cat):
            for key, value in properties.items():
                if value["type"] == "any": properties[key]["description"] += " This parameter can be of any type of JavaScript object in string representation."
                else: value["description"] += f" This is JavaScript {value['type']} type parameter in string representation."
                if value["type"] == "array":
                    value["description"] += f" The list elements are of type {value['items']['type']}; they are not in string representation."
                    del value["items"]
                if value["type"] == "dict":
                    if "properties" in value:
                        value["description"] += f" The dictionary entries have the following schema; they are not in string representation. {json.dumps(value['properties'])}"
                        del value["properties"]
                value["type"] = "string"
    return function


def _cast(properties, mapping=GORILLA_TO_OPENAPI):
    """Copie de bfcl_eval/model_handler/utils.py::_cast_to_openai_type (révision 6ea57973)."""
    for key, value in properties.items():
        if "type" not in value: properties[key]["type"] = "string"
        else:
            var_type = value["type"]
            if var_type == "float":
                properties[key]["format"] = "float"; properties[key]["description"] += " This is a float type value."
            properties[key]["type"] = mapping[var_type] if var_type in mapping else "string"
        if properties[key]["type"] == "array" or properties[key]["type"] == "object":
            if "properties" in properties[key]: properties[key]["properties"] = _cast(properties[key]["properties"], mapping)
            elif "items" in properties[key]:
                properties[key]["items"]["type"] = mapping[properties[key]["items"]["type"]]
                if properties[key]["items"]["type"] == "array" and "items" in properties[key]["items"]:
                    properties[key]["items"]["items"]["type"] = mapping[properties[key]["items"]["items"]["type"]]
                elif properties[key]["items"]["type"] == "object" and "properties" in properties[key]["items"]:
                    properties[key]["items"]["properties"] = _cast(properties[key]["items"]["properties"], mapping)
    return properties


def tools_of(entry, cat):
    """Fonctions de l'entrée -> outils au format OpenAI (noms inchangés, points compris)."""
    out = []
    for item in lang_preprocess(entry["function"], cat):
        item["parameters"]["type"] = "object"; item["parameters"]["properties"] = _cast(item["parameters"]["properties"])
        out.append({"type": "function", "function": item})
    return out


def prompt(tok, entry, cat):
    return tok.apply_chat_template(entry["question"][0], tools=tools_of(entry, cat), add_generation_prompt=True, tokenize=True, reasoning_effort="off")


def items(tok, cats=CATS):
    out = []
    for cat in cats:
        q, _ = load(cat)
        for e in q: out.append(dict(id=e["id"], cat=cat, prompt=prompt(tok, e, cat), max_new=512))
    return out


# ------------------------------------------------------------------------------------------------ notation (hors GPU)
def _checker():
    """Importe le vérificateur AST officiel sans charger les adaptateurs d'API du dépôt (remplace bfcl_eval.constants.model_config
    par un module minimal : le vérificateur n'y lit que `underscore_to_dot`, faux ici car les noms gardent leurs points)."""
    if BF not in sys.path: sys.path.insert(0, BF)
    if "bfcl_eval.constants.model_config" not in sys.modules or not hasattr(sys.modules["bfcl_eval.constants.model_config"], "_formic_stub"):
        stub = types.ModuleType("bfcl_eval.constants.model_config"); stub._formic_stub = True
        stub.MODEL_CONFIG_MAPPING = {"formic": types.SimpleNamespace(underscore_to_dot=False)}
        sys.modules["bfcl_eval.constants.model_config"] = stub
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.constants.enums import Language
    return ast_checker, Language


def _value(v, typ):
    if typ == "string": return v
    import ast as _ast
    s = v.strip()
    try: return json.loads(s)
    except Exception: pass
    try: return _ast.literal_eval(s)
    except Exception: return v


def decode(calls, tools):
    """[(nom, {param: texte})] -> [{nom: {param: valeur}}] ; conversion d'après le type déclaré dans l'outil présenté au modèle."""
    sch = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}; out = []
    for name, args in calls:
        props = sch.get(name, {})
        out.append({name: {k: _value(v, props.get(k, {}).get("type", "any")) for k, v in args.items()}})
    return out


def score(tok, path, cats=CATS):
    """Note un fichier de sorties. Retourne {id: dict(cat, valid, error_type, n_new, complete)}."""
    import q4_agent as A
    ast_checker, Language = _checker()
    gen = {}
    for l in open(path):
        r = json.loads(l); gen[r["id"]] = r["new"]
    res = {}
    for cat in cats:
        q, ans = load(cat); language = Language.JAVA if is_java(cat) else Language.JAVASCRIPT if is_js(cat) else Language.PYTHON
        for e in q:
            if e["id"] not in gen: continue
            new = gen[e["id"]]
            if A.TC_O not in new[:NOCALL]: new = new[:NOCALL]          # règle d'arrêt anticipé (bench_gen.NoCallCutoff)
            r = A.parse_new(tok, new, True); dec = decode(r["calls"], tools_of(e, cat))
            has_call = len(dec) > 0 and not (len(dec) == 1 and len(dec[0]) == 0)
            if "irrelevance" in cat: valid = not has_call; err = None if valid else "irrelevance_error:decoder_success"
            elif "relevance" in cat: valid = has_call; err = None if valid else "relevance_error:decoder_failed"
            elif not has_call: valid = False; err = "ast_decoder:no_call"
            else:
                try:
                    c = ast_checker(e["function"], dec, ans[e["id"]], language, cat, "formic"); valid = bool(c["valid"]); err = c.get("error_type")
                except Exception as ex: valid = False; err = "checker_exception:" + type(ex).__name__
            res[e["id"]] = dict(cat=cat, valid=valid, error_type=err, n_new=len(new), complete=r["complete"], truncated=(A.IM_END not in new and A.EOT not in new), decoded=dec if not valid else None)
    return res
