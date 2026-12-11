"""Numpy reference of the Qwen4 MoE text model (the engine's golden model).

Follows refs/qwen4/modeling_qwen4_moe.py (Qwen4MoeTextModel + lm_head), written for
readability and for dumping per-layer tensors, not for speed. No torch.

Shape of one forward step (a chunk of T new tokens, any T >= 1, with a State that
carries the caches, so prefill and decode are the same code):

  h = embed(ids)                                     [T, H]
  x = repeat(h, hc_count)                            [T, 4H]   hyper-connection streams
  for each layer L:
      if L is a PLE layer: x += ple(x, ids)          n-gram embedding, gated per stream
      a, x0, inj = gated_residual(x)                 a [T, H]: mix of the 4 streams
      a = gdn(a) | qsa_attention(a)                  token mixer
      x = x0 + concat_s(a * inj[s])                  write back into the 4 streams
      m, x0, inj = gated_residual(x)
      m = moe(m)                                     router top-8 + shared expert
      x = x0 + concat_s(m * inj[s])
  logits = lm_head(mixer(x))                         no final RMSNorm: the mixer replaces it

Matmuls run layer by layer over the whole chunk (weights are converted from bf16
once per chunk); recurrences (DeltaNet, convolutions, attention selection) run
token by token in float32, like the decode path of the engine.

Weights come from a `Weights` object: `HFWeights` reads the original sharded
safetensors through export_weights.Checkpoint (memory-mapped bf16), `DictWeights`
wraps a {name: array} dict (tests).

CLI (golden data for the C++ engine):
  python ref_model.py <checkpoint dir> --ids 248044,9707,11 --out goldens/run1 [--layers 0,1,3,39]
writes per-token per-layer hyper-states and the logits as little-endian float32 .bin
files plus manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

F32 = np.float32


# ------------------------------------------------------------------ config


@dataclass
class Config:
    hidden_size: int
    num_hidden_layers: int
    layer_types: list
    vocab_size: int
    rms_norm_eps: float
    # hyper-connections
    hc_count: int
    hc_lowrank: int
    # attention (QSA)
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    # gated DeltaNet
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
    # MoE
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    # n-gram PLE
    ple_layer_ids: list
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    seed: int
    eos_token_id: int

    @staticmethod
    def from_dict(d: dict) -> "Config":
        t = d.get("text_config", d)
        rp = t.get("rope_parameters") or {}
        eos = t.get("eos_token_id")
        eos = eos[0] if isinstance(eos, list) else eos
        n = t["num_hidden_layers"]
        layer_types = t.get("layer_types") or [
            "full_attention" if (i + 1) % t.get("full_attention_interval", 4) == 0 else "linear_attention"
            for i in range(n)
        ]
        return Config(
            hidden_size=t["hidden_size"],
            num_hidden_layers=n,
            layer_types=list(layer_types),
            vocab_size=t["vocab_size"],
            rms_norm_eps=t.get("rms_norm_eps", 1e-6),
            hc_count=t["hc_count"],
            hc_lowrank=t["hc_lowrank"],
            num_attention_heads=t["num_attention_heads"],
            num_key_value_heads=t["num_key_value_heads"],
            head_dim=t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"],
            rope_theta=rp.get("rope_theta", t.get("rope_theta", 10000.0)),
            partial_rotary_factor=rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)),
            indexer_n_heads=t["indexer_n_heads"],
            indexer_kv_heads=t["indexer_kv_heads"],
            indexer_head_dim=t["indexer_head_dim"],
            indexer_budget=t["indexer_budget"],
            indexer_compress_ratio=t["indexer_compress_ratio"],
            linear_num_key_heads=t["linear_num_key_heads"],
            linear_num_value_heads=t["linear_num_value_heads"],
            linear_key_head_dim=t["linear_key_head_dim"],
            linear_value_head_dim=t["linear_value_head_dim"],
            linear_conv_kernel_dim=t["linear_conv_kernel_dim"],
            output_gate_type=t.get("output_gate_type") or t.get("hidden_act", "silu"),
            num_experts=t["num_experts"],
            num_experts_per_tok=t["num_experts_per_tok"],
            norm_topk_prob=t.get("norm_topk_prob", True),
            moe_intermediate_size=t["moe_intermediate_size"],
            shared_expert_intermediate_size=t["shared_expert_intermediate_size"],
            ple_layer_ids=list(t.get("ple_layer_ids") or []),
            ple_embed_dim=t.get("ple_embed_dim", 0),
            ple_conv_kernel_size=t.get("ple_conv_kernel_size", 4),
            ngram_size=t.get("ngram_size", 3),
            heads_per_ngram=t.get("heads_per_ngram", 8),
            ngram_vocab_size_base=t.get("ngram_vocab_size_base", 0),
            make_ngram_vocab_size_divisible_by=t.get("make_ngram_vocab_size_divisible_by", 1),
            seed=t.get("seed", 0),
            eos_token_id=eos,
        )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def ple_index(self, layer: int):
        """Index of the PLE block run before `layer`, or None (ple_layer_ids are 1-based)."""
        return self.ple_layer_ids.index(layer + 1) if layer + 1 in self.ple_layer_ids else None


# ------------------------------------------------------------------ weights


class Weights:
    """name -> float32 array; names are relative to the text model (e.g. 'layers.0.mlp.gate.weight')."""

    def get(self, name: str) -> np.ndarray:
        raise NotImplementedError

    def part(self, name: str, i: int) -> np.ndarray:
        """float32 copy of tensor[i] (first axis), without converting the whole tensor."""
        return self.get(name)[i]

    def has(self, name: str) -> bool:
        raise NotImplementedError

    def rows(self, name: str, ids: np.ndarray) -> np.ndarray:
        """float32 rows of an embedding table."""
        return self.get(name)[ids]

    def buffer(self, name: str):
        """A stored non-float buffer (int64 etc.) or None."""
        return None


class DictWeights(Weights):
    def __init__(self, d: dict, prefix: str = ""):
        self.d = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in d.items()}

    def get(self, name):
        return np.asarray(self.d[name], F32)

    def part(self, name, i):
        return np.asarray(self.d[name][i], F32)

    def has(self, name):
        return name in self.d

    def rows(self, name, ids):
        return np.asarray(self.d[name][ids], F32)

    def buffer(self, name):
        return np.asarray(self.d[name]) if name in self.d else None


class HFWeights(Weights):
    """The original checkpoint (model.safetensors.index.json + shards), bf16 memory-mapped."""

    SMALL = 1 << 22  # cache converted tensors up to 4 MB (norms, routers, gates)

    def __init__(self, path: str):
        from export_weights import LM, Checkpoint

        self.ck = Checkpoint(path)
        self.lm = LM
        self.cache: dict[str, np.ndarray] = {}
        self._shards: dict[str, tuple[list[str], np.ndarray]] = {}

    def _full(self, name):
        if name == "lm_head.weight":
            return name
        return self.lm + name

    def has(self, name):
        return self._full(name) in self.ck.weight_map or bool(self._shard_list(name)[0])

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        a = self.ck.f32(self._full(name))
        if a.nbytes <= self.SMALL:
            self.cache[name] = a
        return a

    def part(self, name, i):
        from q4nx import bf16_bits_to_f32

        r = self.ck.raw(self._full(name))[i]
        return bf16_bits_to_f32(r) if r.dtype == np.uint16 else np.asarray(r, F32)

    def _shard_list(self, name):
        """Split tables: 'X.weight' stored as 'X.shard_<i>.weight', concatenated on dim 0."""
        if name not in self._shards:
            base = self._full(name)[: -len(".weight")] + ".shard_"
            found = sorted(
                (int(k[len(base):].split(".")[0]), k) for k in self.ck.weight_map if k.startswith(base)
            )
            names = [k for _, k in found]
            starts = np.cumsum([0] + [self.ck.info(k)["shape"][0] for k in names])
            self._shards[name] = (names, starts)
        return self._shards[name]

    def rows(self, name, ids):
        from q4nx import bf16_bits_to_f32

        ids = np.asarray(ids)
        full = self._full(name)
        if full in self.ck.weight_map:
            return bf16_bits_to_f32(self.ck.raw(full)[ids.reshape(-1)]).reshape(*ids.shape, -1)
        names, starts = self._shard_list(name)
        flat = ids.reshape(-1)
        out = []
        for i in flat:
            s = int(np.searchsorted(starts, i, side="right") - 1)
            out.append(bf16_bits_to_f32(self.ck.raw(names[s])[int(i - starts[s])]))
        return np.stack(out).reshape(*ids.shape, -1)

    def buffer(self, name):
        full = self._full(name)
        return np.asarray(self.ck.raw(full)) if full in self.ck.weight_map else None


class MyllmWeights(Weights):
    """The engine's exported .myllm directory (export_weights.py): q4nx tensors are dequantized,
    so the reference runs on exactly the weights the C++ engine sees (int8 n-gram included)."""

    SMALL = 1 << 24

    def __init__(self, path: str):
        from export_weights import LM

        with open(os.path.join(path, "header.json")) as f:
            self.h = json.load(f)
        self.path = path
        self.lm = LM
        self.maps: dict[str, np.memmap] = {}
        self.cache: dict[str, np.ndarray] = {}

    def _map(self, fname):
        if fname not in self.maps:
            self.maps[fname] = np.memmap(os.path.join(self.path, fname), dtype=np.uint8, mode="r")
        return self.maps[fname]

    def _full(self, name):
        return name if name == "lm_head.weight" else self.lm + name

    def has(self, name):
        return self._full(name) in self.h["tensors"] or name.endswith(("experts.gate_up_proj", "experts.down_proj"))

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        import q4nx

        e = self.h["tensors"][self._full(name)]
        raw = self._map(e["file"])[e["offset"] : e["offset"] + e["nbytes"]]
        fmt, shape = e["format"], e["shape"]
        if fmt == "q4nx":
            a = q4nx.dequantize(*q4nx.unpack(np.asarray(raw), *shape))
        elif fmt == "bf16":
            a = q4nx.bf16_bits_to_f32(raw.view("<u2")).reshape(shape)
        else:
            a = np.asarray(raw.view({"f32": "<f4", "f16": "<f2"}[fmt]), F32).reshape(shape)
        if a.nbytes <= self.SMALL:
            self.cache[name] = a
        return a

    def part(self, name, i):
        import q4nx

        layer = int(name.split(".")[1])
        x = self.h["experts"]
        base = (layer * x["experts"] + i) * x["expert_bytes"]
        mm = self._map(x["file"])
        mats = {}
        for p in x["parts"]:
            b = np.asarray(mm[base + p["offset"] : base + p["offset"] + p["nbytes"]])
            mats[p["name"]] = q4nx.dequantize(*q4nx.unpack(b, *p["shape"]))
        if name.endswith("gate_up_proj"):
            return np.concatenate([mats["gate"], mats["up"]])
        return mats["down"]

    def rows(self, name, ids):
        import q4nx

        ids = np.asarray(ids)
        flat = ids.reshape(-1)
        if name == "embed_tokens.weight":
            e = self.h["embed"]
            mm = self._map(e["file"])
            out = np.stack([mm[e["offset"] + int(i) * e["row_bytes"] : e["offset"] + (int(i) + 1) * e["row_bytes"]].view("<u2")
                            for i in flat])
            return q4nx.bf16_bits_to_f32(out).reshape(*ids.shape, -1)
        g = self.h["ngram"]
        mm = self._map(g["file"])
        dim, rec, per = g["dim"], g["record_bytes"], g["records_per_page"]
        out = []
        for i in flat:
            at = (int(i) // per) * 4096 + (int(i) % per) * rec
            r = np.asarray(mm[at : at + rec])
            if g["format"] == "nl4":
                scale = q4nx.bf16_bits_to_f32(r[dim // 2:].view("<u2"))[0]
                codes = np.stack([r[:dim // 2] & 15, r[:dim // 2] >> 4], 1).reshape(-1)
                out.append(np.asarray(g["codebook"], F32)[codes] * scale)
            elif g["format"] == "int8":
                scale = q4nx.bf16_bits_to_f32(r[dim:].view("<u2"))[0]
                out.append(r[:dim].view(np.int8).astype(F32) * scale)
            else:
                out.append(q4nx.bf16_bits_to_f32(r.view("<u2")))
        return np.stack(out).reshape(*ids.shape, -1)

    def buffer(self, name):
        key = name.rsplit(".", 1)[-1]
        return np.asarray(self.h["ngram"][key], np.int64) if key in self.h.get("ngram", {}) else None


# ------------------------------------------------------------------ building blocks


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def linear(x, w):
    """x [..., in] @ w[out, in].T"""
    return x @ w.T


def rms_norm(x, w, eps, group=None):
    """Qwen4 RMSNorm: x / rms(x) * (1 + w), optionally per group of `group` features."""
    shape = x.shape
    if group is not None:
        x = x.reshape(*shape[:-1], -1, group)
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y.reshape(shape) * (1.0 + w)


def rms_norm_gated(x, gate, w, eps, act):
    """DeltaNet output norm: w * (x / rms(x)) * act(gate); note plain w (no 1 +)."""
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return w * y * (sigmoid(gate) if act == "sigmoid" else silu(gate))


def l2norm(x, eps=1e-6):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def rope_cos_sin(pos, rotary_dim, theta):
    """cos/sin [len(pos), rotary_dim] (text positions: the mrope sections all coincide)."""
    inv = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    ang = np.asarray(pos, np.float64)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang).astype(F32), np.sin(ang).astype(F32)


def apply_rope(x, cos, sin):
    """x [..., d]; rotate the first cos.shape[-1] features (rotate_half convention), keep the rest."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    half = r // 2
    rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rot * sin, xp], axis=-1)


# ------------------------------------------------------------------ state


@dataclass
class LayerState:
    # gated DeltaNet
    conv: np.ndarray | None = None  # [K-1, conv_dim] previous conv inputs
    rec: np.ndarray | None = None  # [Hv, dk, dv]
    # attention
    k: list = field(default_factory=list)  # per token [Hkv, D] (after norm + rope)
    v: list = field(default_factory=list)
    idx_raw: list = field(default_factory=list)  # per token indexer key [Di] (raw, before pooling)
    idx_keys: list = field(default_factory=list)  # per complete group: compressed key [Di]
    # PLE
    ple_conv: np.ndarray | None = None  # [(K-1)*dil, hc*H] previous normed gated values


@dataclass
class State:
    pos: int = 0
    ids: list = field(default_factory=list)  # all tokens so far (n-gram history)
    layers: list = field(default_factory=list)


# ------------------------------------------------------------------ the model


class RefModel:
    def __init__(self, cfg: Config, w: Weights, dtype=F32):
        self.c = cfg
        self.w = w
        self.dtype = dtype
        self._ple_meta: dict[int, dict] = {}

    def new_state(self) -> State:
        return State(layers=[LayerState() for _ in range(self.c.num_hidden_layers)])

    # ---------------------------------------------------------- hyper-connections

    def gated_residual(self, prefix, x, combine=True):
        c, w = self.c, self.w
        H, S = c.hidden_size, c.hc_count
        hn = rms_norm(x, w.get(f"{prefix}.hc_norm.weight"), c.rms_norm_eps, group=H)
        m = silu(linear(hn, w.get(f"{prefix}.input_mix_weight_down.weight")) / S)
        m = sigmoid(linear(m, w.get(f"{prefix}.input_mix_weight_up.weight")))
        mixed = (m * hn).reshape(*x.shape[:-1], S, H).mean(axis=-2)
        if not combine:
            return mixed
        inj = 2.0 * sigmoid(linear(hn, w.get(f"{prefix}.block_inject_weight.weight")) / S)
        return mixed, inj

    def inject(self, x0, y, inj):
        T, H = y.shape
        return x0 + (y[:, None, :] * inj[:, :, None]).reshape(T, -1)

    # ---------------------------------------------------------- gated DeltaNet

    def gdn(self, L, x, st: LayerState):
        c, w = self.c, self.w
        p = f"layers.{L}.linear_attn"
        Hk, Hv = c.linear_num_key_heads, c.linear_num_value_heads
        dk, dv = c.linear_key_head_dim, c.linear_value_head_dim
        K = c.linear_conv_kernel_dim
        T = x.shape[0]
        qkv = linear(x, w.get(f"{p}.in_proj_qkv.weight"))  # [T, 2*Hk*dk + Hv*dv]
        z = linear(x, w.get(f"{p}.in_proj_z.weight")).reshape(T, Hv, dv)
        b = linear(x, w.get(f"{p}.in_proj_b.weight"))
        a = linear(x, w.get(f"{p}.in_proj_a.weight"))
        conv_w = w.get(f"{p}.conv1d.weight").reshape(qkv.shape[1], K)  # [C, K]
        if st.conv is None:
            st.conv = np.zeros((K - 1, qkv.shape[1]), self.dtype)
            st.rec = np.zeros((Hv, dk, dv), F32)
        hist = np.concatenate([st.conv, qkv], axis=0)  # [K-1+T, C]
        conv = np.stack([np.einsum("kc,ck->c", hist[t : t + K], conv_w) for t in range(T)])
        st.conv = hist[-(K - 1):].copy()
        conv = silu(conv)
        q, k, v = np.split(conv, [Hk * dk, 2 * Hk * dk], axis=-1)
        rep = Hv // Hk
        q = np.repeat(q.reshape(T, Hk, dk), rep, axis=1).astype(F32)
        k = np.repeat(k.reshape(T, Hk, dk), rep, axis=1).astype(F32)
        v = v.reshape(T, Hv, dv).astype(F32)
        q = l2norm(q) / math.sqrt(dk)
        k = l2norm(k)
        beta = sigmoid(b).astype(F32)
        g = (-np.exp(w.get(f"{p}.A_log").astype(F32)) * softplus(a + w.get(f"{p}.dt_bias"))).astype(F32)
        out = np.empty((T, Hv, dv), F32)
        S = st.rec
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            kv_mem = np.einsum("hkv,hk->hv", S, k[t])
            delta = (v[t] - kv_mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", S, q[t])
        st.rec = S
        o = rms_norm_gated(out, z, w.get(f"{p}.norm.weight"), c.rms_norm_eps, c.output_gate_type)
        return linear(o.reshape(T, -1), w.get(f"{p}.out_proj.weight"))

    # ---------------------------------------------------------- QSA attention

    def attention(self, L, x, st: LayerState, pos0, rope_shift=0):
        """rope_shift: RoPE positions are pos0 + t + rope_shift (cache indices stay pos0 + t)."""
        c, w = self.c, self.w
        p = f"layers.{L}.self_attn"
        T = x.shape[0]
        Hq, Hkv, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        eps = c.rms_norm_eps
        cos, sin = rope_cos_sin(np.arange(pos0, pos0 + T) + rope_shift, c.rotary_dim, c.rope_theta)

        qg = linear(x, w.get(f"{p}.q_proj.weight")).reshape(T, Hq, 2 * D)
        q, gate = qg[..., :D], qg[..., D:].reshape(T, Hq * D)
        q = rms_norm(q, w.get(f"{p}.q_norm.weight"), eps)
        k = rms_norm(linear(x, w.get(f"{p}.k_proj.weight")).reshape(T, Hkv, D), w.get(f"{p}.k_norm.weight"), eps)
        v = linear(x, w.get(f"{p}.v_proj.weight")).reshape(T, Hkv, D)
        q = apply_rope(q, cos[:, None], sin[:, None])
        k = apply_rope(k, cos[:, None], sin[:, None])

        # indexer
        Hi, Di, G = c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio
        assert c.indexer_kv_heads == 1
        iqk = linear(x, w.get(f"{p}.indexer.index_qk_proj.weight"))
        iq = rms_norm(iqk[:, : Hi * Di].reshape(T, Hi, Di), w.get(f"{p}.indexer.q_layernorm.weight"), eps)
        iq = apply_rope(iq, cos[:, None], sin[:, None])
        ik = iqk[:, Hi * Di:]
        k_ln = w.get(f"{p}.indexer.k_layernorm.weight")
        group_budget = c.indexer_budget // G

        scale = 1.0 / math.sqrt(D)
        out = np.empty((T, Hq, D), F32)
        for t in range(T):
            n = pos0 + t + 1  # tokens visible to this query (inclusive)
            st.k.append(k[t])
            st.v.append(v[t])
            st.idx_raw.append(ik[t])
            if n % G == 0:  # a group just completed: compress it
                gi = n // G - 1
                pooled = np.mean(np.stack(st.idx_raw[gi * G : n]), axis=0)
                gc, gs = rope_cos_sin([gi * G + rope_shift], c.rotary_dim, c.rope_theta)
                st.idx_keys.append(apply_rope(rms_norm(pooled, k_ln, eps), gc[0], gs[0]))
            n_groups = n // G
            sel = []
            if n_groups:
                keys = np.stack(st.idx_keys[:n_groups])  # [g, Di]
                score = np.maximum(iq[t] @ keys.T, 0).sum(axis=0) / math.sqrt(Di)  # [g]
                if n_groups > group_budget:
                    top = np.argsort(-score, kind="stable")[:group_budget]
                else:
                    top = np.arange(n_groups)
                sel = (np.sort(top)[:, None] * G + np.arange(G)).reshape(-1).tolist()
            sel += list(range(n_groups * G, n))  # tail: incomplete group, includes this token
            Ks = np.stack([st.k[j] for j in sel])  # [s, Hkv, D]
            Vs = np.stack([st.v[j] for j in sel])
            rep = Hq // Hkv
            Kh = np.repeat(Ks, rep, axis=1)  # [s, Hq, D]
            Vh = np.repeat(Vs, rep, axis=1)
            sc = np.einsum("hd,shd->hs", q[t], Kh) * scale
            sc = sc - sc.max(axis=-1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(axis=-1, keepdims=True)
            out[t] = np.einsum("hs,shd->hd", pr, Vh)
        o = out.reshape(T, Hq * D) * sigmoid(gate)
        return linear(o, w.get(f"{p}.o_proj.weight"))

    # ---------------------------------------------------------- MoE

    def moe(self, L, x):
        c, w = self.c, self.w
        p = f"layers.{L}.mlp"
        T = x.shape[0]
        I = c.moe_intermediate_size
        logits = linear(x, w.get(f"{p}.gate.weight"))  # [T, E]
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        top = np.argsort(-probs, axis=-1, kind="stable")[:, : c.num_experts_per_tok]
        tw = np.take_along_axis(probs, top, axis=-1)
        if c.norm_topk_prob:
            tw = tw / tw.sum(axis=-1, keepdims=True)
        y = np.zeros_like(x)
        for e in np.unique(top):
            rows, slot = np.nonzero(top == e)
            gu = w.part(f"{p}.experts.gate_up_proj", int(e))  # [2I, H]
            dn = w.part(f"{p}.experts.down_proj", int(e))  # [H, I]
            h = linear(x[rows], gu)
            h = silu(h[:, :I]) * h[:, I:]
            y[rows] += linear(h, dn) * tw[rows, slot][:, None]
        sp = f"{p}.shared_expert"
        h = silu(linear(x, w.get(f"{sp}.gate_proj.weight"))) * linear(x, w.get(f"{sp}.up_proj.weight"))
        sh = linear(h, w.get(f"{sp}.down_proj.weight"))
        sh = sh * sigmoid(linear(x, w.get(f"{p}.shared_expert_gate.weight")))
        self.last_routing = (top, tw)
        return y + sh

    # ---------------------------------------------------------- n-gram PLE

    def ple_meta(self, L):
        if L in self._ple_meta:
            return self._ple_meta[L]
        c = self.c
        idx = c.ple_index(L)
        heads = (c.ngram_size - 1) * c.heads_per_ngram
        sizes, offsets, total = [], [], 0
        prime = c.ngram_vocab_size_base - 1
        # head i (global idx*heads + i) uses the (global+1)-th prime after base-1
        for _ in range(idx * heads):
            prime = _next_prime(prime)
        for _ in range(heads):
            prime = _next_prime(prime)
            sizes.append(prime)
            offsets.append(total)
            total += prime
        mult = build_layer_multipliers(c.vocab_size, c.ngram_size, idx, c.seed)
        pe = f"layers.{L}.ple.ple_embedding"
        # The buffers stored in the checkpoint are authoritative: on the real Qwen4 checkpoint the
        # multipliers differ from build_layer_multipliers (the formula matches only our test checkpoints).
        m = {"mult": mult, "sizes": np.array(sizes, np.int64), "offsets": np.array(offsets, np.int64)}
        for key, mk in (("layer_multipliers", "mult"), ("ngram_heads_vocab_sizes", "sizes"), ("ngram_heads_offsets", "offsets")):
            stored = self.w.buffer(f"{pe}.{key}")
            if stored is None:
                continue
            stored = np.asarray(stored, np.int64).reshape(-1)
            if not np.array_equal(stored, m[mk]):
                print(f"ple_meta: layer {L} {key}: using the stored buffer {stored.tolist()[:4]} "
                      f"(computed {m[mk].tolist()[:4]})", file=sys.stderr)
                m[mk] = stored
        self._ple_meta[L] = m
        return m

    def ngram_ids(self, L, history, n_new):
        """Row ids [n_new, heads] for the last n_new tokens of `history` (all tokens so far)."""
        c = self.c
        meta = self.ple_meta(L)
        eos = c.eos_token_id
        ctx = c.ngram_size - 1
        hist = [eos] * ctx + list(history)  # the model pads the context with EOS
        out = []
        for i in range(len(hist) - n_new, len(hist)):
            last_eos = max((j for j in range(i) if hist[j] == eos), default=-1)
            shifted = []
            for s in range(c.ngram_size):
                src = i - s
                ok = src >= 0 and src >= last_eos + 1
                shifted.append(hist[src] if (ok or s == 0) else eos)
            ids = []
            for n in range(2, c.ngram_size + 1):
                mixed = np.int64(shifted[0]) * meta["mult"][0]
                for s in range(1, n):
                    mixed = np.bitwise_xor(mixed, np.int64(shifted[s]) * meta["mult"][s])
                h0 = (n - 2) * c.heads_per_ngram
                sz = meta["sizes"][h0 : h0 + c.heads_per_ngram]
                ids.append(np.remainder(mixed, sz) + meta["offsets"][h0 : h0 + c.heads_per_ngram])
            out.append(np.concatenate(ids))
        return np.stack(out)

    def ple(self, L, x, st: State, ls: LayerState, n_new):
        c, w = self.c, self.w
        p = f"layers.{L}.ple"
        H, S, eps = c.hidden_size, c.hc_count, c.rms_norm_eps
        T = x.shape[0]
        with np.errstate(over="ignore"):
            ids = self.ngram_ids(L, st.ids, n_new)  # [T, heads]
        e = w.rows(f"{p}.ple_embedding.ngram_embedding.weight", ids).reshape(T, -1)
        key = rms_norm(linear(e, w.get(f"{p}.key_proj.weight")), w.get(f"{p}.norm_key.weight"), eps, group=H)
        val = linear(e, w.get(f"{p}.value_proj.weight"))
        qry = rms_norm(x, w.get(f"{p}.norm_query.weight"), eps, group=H)
        g = (key.reshape(T, S, H) * qry.reshape(T, S, H)).sum(-1, keepdims=True) / math.sqrt(H)
        g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
        gv = (sigmoid(g) * val[:, None, :]).reshape(T, S * H)
        gvn = rms_norm(gv, w.get(f"{p}.norm_conv.weight"), eps, group=H)
        K, dil = c.ple_conv_kernel_size, c.ngram_size
        cw = w.get(f"{p}.conv1d.weight").reshape(S * H, K)
        span = (K - 1) * dil
        if ls.ple_conv is None:
            ls.ple_conv = np.zeros((span, S * H), self.dtype)
        hist = np.concatenate([ls.ple_conv, gvn], axis=0)
        conv = np.stack([np.einsum("kc,ck->c", hist[t : t + span + 1 : dil], cw) for t in range(T)])
        ls.ple_conv = hist[-span:].copy()
        self.last_ngram_ids = ids
        return gv + silu(conv)

    # ---------------------------------------------------------- forward

    def forward(self, ids, st: State, trace=None, layers=None):
        """Run a chunk of new tokens; returns logits [T, V]. trace(name, layer, array[T, ...]) records tensors."""
        c, w = self.c, self.w
        ids = [int(i) for i in ids]
        T = len(ids)
        pos0 = st.pos
        st.ids.extend(ids)
        n_layers = c.num_hidden_layers if layers is None else layers
        tr = trace or (lambda *a: None)

        h = w.rows("embed_tokens.weight", np.array(ids)).astype(self.dtype)
        tr("embed", -1, h)
        x = np.tile(h, (1, c.hc_count))
        for L in range(n_layers):
            ls = st.layers[L]
            if c.ple_index(L) is not None:
                x = x + self.ple(L, x, st, ls, T)
                tr("ple_out", L, x)
            a, inj = self.gated_residual(f"layers.{L}.attn_hyper_connection", x)
            tr("attn_in", L, a)
            if c.layer_types[L] == "linear_attention":
                a = self.gdn(L, a, ls)
            else:
                a = self.attention(L, a, ls, pos0)
            tr("attn_out", L, a)
            x = self.inject(x, a, inj)
            m, inj = self.gated_residual(f"layers.{L}.mlp_hyper_connection", x)
            tr("mlp_in", L, m)
            m = self.moe(L, m)
            tr("experts", L, self.last_routing[0].astype(np.int32))
            tr("mlp_out", L, m)
            x = self.inject(x, m, inj)
            tr("layer_out", L, x)
        st.pos += T
        if layers is not None and layers < c.num_hidden_layers:
            return None
        y = self.gated_residual("hyper_connection_mixer", x, combine=False)
        tr("final", -1, y)
        return linear(y, w.get("lm_head.weight"))


# ------------------------------------------------------------------ n-gram helpers (from the reference)

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab, ngram_size, ple_index, seed) -> np.ndarray:
    max_long = (1 << 63) - 1
    half = max(1, (max_long // max(unigram_vocab, 1)) // 2)
    base = seed + 10007 * ple_index
    return np.array(
        [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)], np.int64
    )


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _next_prime(v: int) -> int:
    v += 1
    while not _is_prime(v):
        v += 1
    return v


# ------------------------------------------------------------------ CLI: goldens


def load(path: str) -> RefModel:
    """A checkpoint directory (config.json + safetensors) or an exported .myllm (header.json)."""
    if os.path.exists(os.path.join(path, "header.json")):
        w = MyllmWeights(path)
        return RefModel(Config.from_dict(w.h["config"]), w)
    with open(os.path.join(path, "config.json")) as f:
        cfg = Config.from_dict(json.load(f))
    return RefModel(cfg, HFWeights(path))


def main():
    ap = argparse.ArgumentParser(description="Qwen4 numpy reference: golden tensors for the engine")
    ap.add_argument("checkpoint")
    ap.add_argument("--ids", required=True, help="comma-separated token ids (prompt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all", help="layers whose tensors are dumped: all | none | 0,1,3")
    ap.add_argument("--decode", type=int, default=0, help="greedy decode N more tokens, one step each")
    ap.add_argument("--topk", type=int, default=20)
    o = ap.parse_args()

    model = load(o.checkpoint)
    c = model.c
    dump = set(range(c.num_hidden_layers)) if o.layers == "all" else (
        set() if o.layers == "none" else {int(s) for s in o.layers.split(",")})
    os.makedirs(o.out, exist_ok=True)
    manifest = {"config": c.__dict__, "steps": []}

    def run_step(step, ids, st):
        files = []

        def trace(name, layer, a):
            if layer >= 0 and layer not in dump:
                return
            fn = f"s{step:03d}_{name}" + (f"_L{layer:02d}" if layer >= 0 else "") + ".bin"
            arr = np.ascontiguousarray(a, np.int32 if a.dtype.kind == "i" else "<f4")
            arr.tofile(os.path.join(o.out, fn))
            files.append({"name": name, "layer": layer, "file": fn, "dtype": str(arr.dtype), "shape": list(arr.shape)})

        t0 = time.time()
        logits = model.forward(ids, st, trace=trace)
        dt = time.time() - t0
        fn = f"s{step:03d}_logits.bin"
        np.ascontiguousarray(logits, "<f4").tofile(os.path.join(o.out, fn))
        files.append({"name": "logits", "layer": -1, "file": fn, "dtype": "float32", "shape": list(logits.shape)})
        last = logits[-1]
        top = np.argsort(-last)[: o.topk]
        manifest["steps"].append({"ids": [int(i) for i in ids], "pos0": st.pos - len(ids), "seconds": round(dt, 2),
                                  "files": files, "top_ids": top.tolist(),
                                  "top_logits": [float(last[i]) for i in top]})
        print(f"step {step}: {len(ids)} token(s) in {dt:.1f} s, next id {int(top[0])} ({last[top[0]]:.3f})", flush=True)
        return int(top[0])

    st = model.new_state()
    prompt = [int(s) for s in o.ids.split(",")]
    nxt = run_step(0, prompt, st)
    for i in range(o.decode):
        nxt = run_step(i + 1, [nxt], st)
    with open(os.path.join(o.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("wrote", os.path.join(o.out, "manifest.json"))


if __name__ == "__main__":
    main()
