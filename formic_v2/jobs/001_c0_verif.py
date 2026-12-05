# Formic V2 — C0 : vérifications du pod et du professeur (dérivé de formic_inkling/jobs/001_gen_test.py et 002_teacher_gen.py)
import os, sys, json, time, platform, subprocess, hashlib, importlib.metadata as md
import torch, torch.nn.functional as F
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
out = {}
# 1. Blackwell : produit de matrices BF16 sur le GPU contre le même produit en FP64 sur CPU
torch.manual_seed(0)
a = torch.randn(512, 512); b = torch.randn(512, 512)
ref = (a.double() @ b.double())
g = (a.cuda().bfloat16() @ b.cuda().bfloat16()).float().cpu().double()
g32 = (a.cuda() @ b.cuda()).cpu().double()
out["matmul"] = dict(rel_err_bf16=float((g - ref).norm() / ref.norm()), rel_err_fp32=float((g32 - ref).norm() / ref.norm()),
                     capability=torch.cuda.get_device_capability(0), arch_list=torch.cuda.get_arch_list())
print("matmul", out["matmul"])
# 2. environnement
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
tree = [f for f in os.listdir(MODEL_DIR + "/.cache/huggingface/trees")]
files = {f: os.path.getsize(os.path.join(MODEL_DIR, f)) for f in sorted(os.listdir(MODEL_DIR)) if os.path.isfile(os.path.join(MODEL_DIR, f))}
py = {f: hashlib.sha256(open(os.path.join(MODEL_DIR, f), "rb").read()).hexdigest() for f in files if f.endswith(".py") or f.endswith(".json") or f == "tiktoken.model"}
out["env"] = dict(
    date_utc=sh("date -u +%Y-%m-%dT%H:%M:%SZ"), gpu=torch.cuda.get_device_name(0), gpu_mem_mib=int(sh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits")),
    driver=sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"), cuda_torch=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    ram_cgroup_bytes=int(open("/sys/fs/cgroup/memory.max").read()), cpu_quota=open("/sys/fs/cgroup/cpu.max").read().strip(), nproc=os.cpu_count(),
    disk=sh("df -B1 --output=size,used,avail /workspace | tail -1").split(), workspace_mount=sh("findmnt -n -o SOURCE,FSTYPE -T /workspace"),
    python=platform.python_version(), kernel=platform.release(),
    packages={p: md.version(p) for p in ("torch", "transformers", "safetensors", "tokenizers", "tiktoken", "accelerate", "numpy", "huggingface_hub", "datasets", "kernels", "pillow")},
    model=dict(repo="Qwen/Qwen4-35B-A3B", revision=tree[0].replace(".json", "") if tree else None, files=files, sha256_code_and_config=py,
               architecture_source="transformers 5.26.0 natif (models/qwen4_moe) ; tokeniseur : tokenization_qwen4.py + encoding_qwen4.py du dépôt, importés par chemin",
               remote_py_files_read=["encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py"],
               remote_py_files_executed=["tokenization_qwen4.py", "encoding_qwen4.py"]),
    hub_kernels=dict(USE_HUB_KERNELS=os.environ.get("USE_HUB_KERNELS"), HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE"),
                     note="au premier chargement (20:16 UTC, avant désactivation) le paquet `kernels` a téléchargé kernels-community/{activation,einops,fla,mamba-ssm} (~826 Mo) dans le cache HF ; non chargés, non utilisés"),
    experts_implementation=model.config.text_config._experts_implementation, attn_implementation=model.config.text_config._attn_implementation)
# 3. mémoire mesurée par famille
fam = {}
for n, p in model.named_parameters():
    f = q4_model.family(n.replace("model.language_model.", "").replace("model.", "")) if not n.startswith("lm_head") else "tete"
    d = fam.setdefault(f, dict(params=0, bytes=0, device=str(p.device))); d["params"] += p.numel(); d["bytes"] += p.numel() * p.element_size()
out["memory"] = dict(by_family=fam, gpu_allocated_bytes=torch.cuda.memory_allocated(), gpu_reserved_bytes=torch.cuda.memory_reserved(),
                     total_params_loaded=sum(d["params"] for d in fam.values()))
for k, v in sorted(fam.items(), key=lambda x: -x[1]["bytes"]): print("%-10s %14d poids %8.3f Go %s" % (k, v["params"], v["bytes"] / 1e9, v["device"]))
print("GPU alloué %.2f Go" % (torch.cuda.memory_allocated() / 1e9))
json.dump(out, open(RES + "/env.json", "w"), indent=1, ensure_ascii=False)
# 4. générations
eq = q4_model.encoder_module()
def gen(msgs, tools=None, max_new=256, **kw):
    ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True, **kw)
    x = torch.tensor([ids], device="cuda")
    t = time.time()
    o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False, pad_token_id=248044, eos_token_id=[248046, 248044])
    new = o[0, len(ids):].tolist(); dt = time.time() - t
    try: parsed = eq.parse_assistant_response_ids([248068] + new if kw.get("enable_thinking", True) is not False and kw.get("reasoning_effort") != "off" else [248068, 248069] + new, tok)
    except Exception as e: parsed = dict(error=str(e))
    return dict(prompt_tokens=len(ids), new_tokens=len(new), seconds=dt, tok_per_s=len(new) / dt, text=tok.decode(new), parsed=parsed)
G = {}
G["pensee_high"] = gen([{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Answer briefly."}], max_new=400)
G["sans_pensee"] = gen([{"role": "user", "content": "Explique en deux phrases ce qu'est une table de hachage."}], max_new=200, enable_thinking=False)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search_web", "description": "Search the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}}}]
G["appel_outil"] = gen([{"role": "user", "content": "What's the weather in Lyon right now, in celsius?"}], tools=tools, max_new=300, reasoning_effort="low")
G["appel_outil_sans_pensee"] = gen([{"role": "user", "content": "What's the weather in Lyon right now, in celsius?"}], tools=tools, max_new=200, enable_thinking=False)
for k, v in G.items(): print("=== %s (%d jetons, %.1f j/s)\n%s\n--- analysé : %s" % (k, v["new_tokens"], v["tok_per_s"], v["text"][:1500], json.dumps(v["parsed"], ensure_ascii=False)[:600]))
out["generations"] = G
json.dump(out, open(RES + "/c0_verif.json", "w"), indent=1, ensure_ascii=False)
# 5. débit du forward (fenêtres de 2048 jetons de texte réel : le README répété, simple banc)
txt = open(MODEL_DIR + "/README.md").read() * 30
ids = tok.encode(txt, allow_special_tokens=False)
B = {}
for bs in (4, 8):
    x = torch.tensor(ids[:bs * 2048], device="cuda").view(bs, 2048)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        for _ in range(2): h = model.model.language_model(input_ids=x).last_hidden_state
    torch.cuda.synchronize(); dt = (time.time() - t) / 2
    B[f"bs{bs}x2048"] = dict(seconds=dt, tok_per_s=bs * 2048 / dt, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    print("forward bs=%d : %.2fs, %.0f jetons/s, pic %.1f Gio" % (bs, dt, bs * 2048 / dt, B[f"bs{bs}x2048"]["peak_gib"]))
out["forward_bench"] = B
json.dump(out, open(RES + "/c0_verif.json", "w"), indent=1, ensure_ascii=False)
