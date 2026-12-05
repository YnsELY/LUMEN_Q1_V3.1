"""ctypes binding of the Qwen4 (Formic V2) model of the core library (fm_q4_* of native/q4.inc). The model handle is a Model of
the core, so the generic methods of formic.native.Model (FV2 build / attach / verify, GPU init / placement, matrix access, fused
decode + GEMV) apply unchanged.

State of the port (5 Dec 2026): the native side loads the package (20 894 E8 matrices, index of decoder states) and computes
every E8 linear; the text graph itself still runs in Python (`Q4Engine`, the graph of formic/q4/ref.py with its E8 linears routed to
the core). It is exact with respect to the package (weights are never densified: decoded during the products) but slow: it is
the test rig of the native graph to come (native/q4.inc, then q4_gpu.inc), not the final engine. See docs/PLAN_PORTAGE_QWEN4.md.
"""
import ctypes, os
import numpy as np
from .. import native as qn
from .pkg import Q4Package, text_config
from .ref import Q4Ref, F32

i32 = ctypes.c_int32; f32 = ctypes.c_float


class FmQ4Config(ctypes.Structure):
    _fields_ = [(n, i32) for n in ("hidden", "n_layers", "vocab", "n_heads", "n_kv", "head_dim", "lin_nk", "lin_nv", "lin_dk", "lin_dv", "conv_k",
                                    "n_exp", "top_k", "inter", "shared_inter", "hc_count", "hc_lowrank", "rot_dim", "idx_heads", "idx_kv", "idx_hd",
                                    "idx_budget", "idx_group", "ple_layer", "ple_embed", "ple_conv_k", "ple_dil", "gate_sigmoid", "bf16_flow")] + \
              [("pad", i32 * 3), ("eps", f32), ("rope_theta", f32), ("fpad", f32 * 6), ("layer_is_attn", i32 * 128)]


_sig_done = False


def lib():
    global _sig_done
    L = qn.lib()
    if not _sig_done:
        vp = ctypes.c_void_p
        for name, (args, res) in {
            "fm_q4_load": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(FmQ4Config), i32, i32, i32], vp), "fm_q4_free": ([vp], None),
            "fm_q4_info": ([vp, ctypes.POINTER(ctypes.c_double), i32], i32), "fm_q4_api_version": ([], i32),
            # native blocks of the text graph (optional: a core built before they were written does not have them)
            "fm_q4_hc": ([vp, i32, i32, vp, i32, vp, vp], i32), "fm_q4_inject": ([vp, vp, vp, vp, i32, vp], i32),
            "fm_q4_moe": ([vp, i32, vp, i32, vp, vp, vp], i32), "fm_q4_expert_counts": ([vp, vp, i32], i32),
            "fm_q4_gdn": ([vp, i32, vp, i32, vp, vp, vp], i32),
        }.items():
            fn = getattr(L, name, None)
            if fn is None:
                continue
            fn.argtypes = args; fn.restype = res
        _sig_done = True
    return L


def make_config(config_json):
    c = text_config(config_json); raw = c["raw"]; cfg = FmQ4Config()
    for k in ("hidden", "n_layers", "vocab", "n_heads", "n_kv", "head_dim", "lin_nk", "lin_nv", "lin_dk", "lin_dv", "conv_k", "n_exp", "top_k", "inter",
              "shared_inter", "hc_count", "hc_lowrank"):
        setattr(cfg, k, int(c[k]))
    cfg.rot_dim = int(c["head_dim"] * c["partial_rotary"]); cfg.idx_heads = raw["indexer_n_heads"]; cfg.idx_kv = raw["indexer_kv_heads"]
    cfg.idx_hd = raw["indexer_head_dim"]; cfg.idx_budget = raw["indexer_budget"]; cfg.idx_group = raw["indexer_compress_ratio"]
    ids = c["ple_layer_ids"]
    if len(ids) > 1: raise ValueError("more than one PLE layer: not supported")
    cfg.ple_layer = int(ids[0]) if ids else 0; cfg.ple_embed = raw.get("ple_embed_dim", c["hidden"]); cfg.ple_conv_k = raw.get("ple_conv_kernel_size", 4)
    cfg.ple_dil = raw.get("ngram_size", 3); cfg.gate_sigmoid = 1 if c["output_gate"] == "sigmoid" else 0; cfg.bf16_flow = 1
    cfg.eps = c["eps"]; cfg.rope_theta = c["rope_theta"]
    if len(c["layer_types"]) != c["n_layers"] or any(x not in ("linear_attention", "full_attention") for x in c["layer_types"]):
        raise ValueError("unsupported layer_types")
    for i, x in enumerate(c["layer_types"]): cfg.layer_is_attn[i] = 1 if x == "full_attention" else 0
    return c, cfg


class Q4Model(qn.Model):
    """Formic V2 package opened by the core. Same cache layout as the other models: <cache>/fe8_index_v1.bin, <cache>/fv1/."""

    def __init__(self, core_dir, cache_dir, config, threads=0, page_bytes=65536, check_crc=False):
        self.pkg = core_dir; self.cache = cache_dir; self.package = Q4Package(core_dir, config=config)
        self.c, self.cfg = make_config(self.package.config)
        os.makedirs(cache_dir, exist_ok=True)
        self.h = lib().fm_q4_load(core_dir.encode("utf-8"), cache_dir.encode("utf-8"), ctypes.byref(self.cfg), int(threads), int(page_bytes), 1 if check_crc else 0)
        if not self.h:
            raise RuntimeError("fm_q4_load failed: " + qn._err())
        self.vocab = self.c["vocab"]; self.hidden = self.c["hidden"]; self.n_layers = self.c["n_layers"]; self._ids = {}

    def close(self):
        if getattr(self, "h", None):
            lib().fm_q4_free(self.h); self.h = None

    def __del__(self):
        try: self.close()
        except Exception: pass

    def q4_info(self):
        a = (ctypes.c_double * 7)(); lib().fm_q4_info(self.h, a, 7)
        return dict(zip(["matrices", "index_built", "index_loaded", "index_bytes", "index_build_s", "e8_weights", "matrix_bytes"], list(a)))

    def gemv(self, name, X):
        """Y [T, m] = bf16(W X[t]) for the E8 matrix `name`, by the fused decode + GEMV kernel of the core."""
        i = self._ids.get(name)
        if i is None: i = self._ids[name] = self.matrix_id(name)
        return self.matrix_gemv(i, X)


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p) if a is not None else None


class _Lazy:
    """Stands for an E8 matrix of the package in the oracle graph: `lin` sends the product to the core instead of using a
    decoded array."""
    def __init__(self, model, name): self.model = model; self.name = name


class Q4Engine(Q4Ref):
    """The text graph of the oracle with every E8 linear computed by the core (weights stay compressed). Small bf16 tensors
    (norms, routers, in_proj_a / b, convolutions, PLE projections) are read by the Python package reader as in the oracle."""

    def __init__(self, model, native_blocks=True):
        super().__init__(model.package); self.model = model
        self.native_blocks = native_blocks and all(hasattr(lib(), f) for f in ("fm_q4_hc", "fm_q4_inject", "fm_q4_moe", "fm_q4_gdn"))

    # ---- blocks computed entirely by the core (native/q4.inc): hyper-connections, injection, MoE
    def gated_residual(self, prefix, x, combine=True):
        if not self.native_blocks: return super().gated_residual(prefix, x, combine)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; mixed = np.empty((T, c["hidden"]), F32)
        if prefix == "hyper_connection_mixer": layer, which = 0, 2
        else: layer = int(prefix.split(".")[1]); which = 0 if ".attn_hyper_connection" in prefix else 1
        inj = np.empty((T, c["hc_count"]), F32) if (combine and which != 2) else None
        if lib().fm_q4_hc(self.model.h, layer, which, _p(x), T, _p(mixed), _p(inj)) != 0: raise RuntimeError(qn._err())
        return (mixed, x, inj) if combine else mixed

    def inject(self, hyper_input, block_out, inj):
        if not self.native_blocks: return Q4Ref.inject(hyper_input, block_out, inj)
        h = np.ascontiguousarray(hyper_input, F32); b = np.ascontiguousarray(block_out, F32); w = np.ascontiguousarray(inj, F32); out = np.empty_like(h)
        lib().fm_q4_inject(self.model.h, _p(h), _p(b), _p(w), h.shape[0], _p(out)); return out

    def moe(self, i, x):
        if not self.native_blocks: return super().moe(i, x)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; y = np.empty((T, c["hidden"]), F32)
        idx = np.empty((T, c["top_k"]), np.int32); w = np.empty((T, c["top_k"]), F32)
        if lib().fm_q4_moe(self.model.h, int(i), _p(x), T, _p(y), _p(idx), _p(w)) != 0: raise RuntimeError(qn._err())
        return y, dict(logits=None, weights=w, indices=idx.astype(np.int64))

    def delta_net(self, i, x, state=None):
        if not self.native_blocks: return super().delta_net(i, x, state)
        c = self.c; x = np.ascontiguousarray(x, F32); T = x.shape[0]; C = 2 * c["lin_nk"] * c["lin_dk"] + c["lin_nv"] * c["lin_dv"]
        if state is None: state = dict(conv=np.zeros((c["conv_k"] - 1, C), F32), S=np.zeros((c["lin_nv"], c["lin_dk"], c["lin_dv"]), F32))
        state["conv"] = np.ascontiguousarray(state["conv"], F32); state["S"] = np.ascontiguousarray(state["S"], F32); y = np.empty((T, c["hidden"]), F32)
        if lib().fm_q4_gdn(self.model.h, int(i), _p(x), T, _p(state["conv"]), _p(state["S"]), _p(y)) != 0: raise RuntimeError(qn._err())
        return y, state

    def expert_counts(self, reset=False):
        c = self.c; out = np.zeros((c["n_layers"], c["n_exp"]), np.int64); lib().fm_q4_expert_counts(self.model.h, _p(out), 1 if reset else 0); return out

    def W(self, name):
        return _Lazy(self.model, name)

    def drop(self, prefix):
        pass

    def embed(self, toks):
        i = self.model.matrix_id("embed_tokens"); rows = []
        for t in np.asarray(toks, np.int64):
            _, B, _ = self.model.matrix_decode(i, int(t), int(t) + 1, codes=False, bf16=True, steps=False)
            rows.append((B[0].astype(np.uint32) << 16).view(np.float32))
        return np.tile(np.stack(rows), (1, self.c["hc_count"]))

    def moe_expert_mats(self, i, used):
        return {e: (_Lazy(self.model, f"layers.{i}.mlp.experts.gate_up_proj.{e}"), _Lazy(self.model, f"layers.{i}.mlp.experts.down_proj.{e}")) for e in used}
