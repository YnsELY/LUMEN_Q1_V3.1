"""Serveur de laboratoire Formic V2 (dérivé de formic_inkling/lab/lab_server_ink.py) : charge le professeur Qwen4-35B-A3B
une fois (q4_model.load_teacher : tout sur le GPU sauf la table PLE, en RAM) et exécute les jobs déposés dans la file.
Usage : python -B lab_server_v2.py   (jobs : /workspace/work_v2/queue/NNN_nom.py -> logs/NNN_nom.log)"""
import os, sys, time, glob, traceback, io, contextlib
os.environ["USE_HUB_KERNELS"] = "NO"          # pas de noyaux compilés téléchargés du Hub : PyTorch pur
os.environ["HF_HUB_OFFLINE"] = "1"          # le serveur ne touche jamais le réseau
import torch
QUEUE = "/workspace/work_v2/queue"; LOGS = "/workspace/work_v2/logs"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs(QUEUE, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
open("/workspace/work_v2/server.pid", "w").write(str(os.getpid()))
t0 = time.time()
import q4_model
tok = q4_model.load_tokenizer()
model = q4_model.load_teacher()
print("loaded in %.1fs" % (time.time() - t0), flush=True)
NS = {"model": model, "tok": tok, "torch": torch, "MODEL_DIR": q4_model.MODEL_DIR, "q4_model": q4_model}

class Tee(io.TextIOBase):
    def __init__(self, f): self.f = f
    def write(self, s):
        self.f.write(s); self.f.flush(); return len(s)

while True:
    jobs = sorted(glob.glob(os.path.join(QUEUE, "*.py")))
    if not jobs:
        if os.path.exists(os.path.join(QUEUE, "STOP")): break
        time.sleep(1.0); continue
    job = jobs[0]; name = os.path.basename(job)[:-3]
    log = os.path.join(LOGS, name + ".log")
    src = open(job).read()
    os.rename(job, os.path.join(LOGS, name + ".py.ran"))
    with open(log, "w") as f, contextlib.redirect_stdout(Tee(f)), contextlib.redirect_stderr(Tee(f)):
        ts = time.time()
        try:
            exec(compile(src, job, "exec"), NS)
            status = "OK"
        except BaseException as e:
            traceback.print_exc(); status = "ERROR"
            if isinstance(e, KeyboardInterrupt): raise
        print("\n[job %s %s in %.1fs]" % (name, status, time.time() - ts))
    open(os.path.join(LOGS, name + ".done"), "w").write(status)
    torch.cuda.empty_cache()
