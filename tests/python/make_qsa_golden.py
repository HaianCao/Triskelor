"""Golden data for the C++ QSA layer (tests/test_qsa.cpp) at the real Qwen4 sizes.

Random weights: q4nx for q/k/v/o and the indexer projection, float32 norms. The
indexer budget is lowered (default 64 tokens = 16 groups) so that top-k group
selection is active within a short sequence; everything else is the real config.
Reference output = ref_model.attention on the dequantized weights.

  python make_qsa_golden.py <out dir> [--tokens 160] [--budget 64]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import q4nx  # noqa: E402
import ref_model as R  # noqa: E402

DEFAULT_CONFIG = "models/triskelor/qwen4-35b-a3b/config.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=160)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    cfg = R.Config.from_dict(json.load(open(o.config)))
    cfg.indexer_budget = o.budget
    rng = np.random.default_rng(o.seed)
    H, D = cfg.hidden_size, cfg.head_dim
    Hq, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    Di, Hi = cfg.indexer_head_dim, cfg.indexer_n_heads
    os.makedirs(o.out, exist_ok=True)

    def save(name, a):
        np.ascontiguousarray(a).tofile(os.path.join(o.out, name))

    p = "layers.3.self_attn"
    w = {}
    for fname, wname, n, k in (("q", "q_proj", Hq * 2 * D, H), ("k", "k_proj", Hkv * D, H), ("v", "v_proj", Hkv * D, H),
                               ("o", "o_proj", H, Hq * D), ("idx", "indexer.index_qk_proj", (Hi + 1) * Di, H)):
        f = rng.standard_normal((n, k)).astype(np.float32) / np.sqrt(k)
        blocks = q4nx.quantize_pack(f)
        save(f"{fname}.q4nx", blocks)
        w[f"{p}.{wname}.weight"] = q4nx.dequantize(*q4nx.unpack(blocks, n, k))
    for fname, wname, n in (("q_norm", "q_norm", D), ("k_norm", "k_norm", D),
                            ("iq_norm", "indexer.q_layernorm", Di), ("ik_norm", "indexer.k_layernorm", Di)):
        a = (0.1 * rng.standard_normal(n)).astype(np.float32)
        save(f"{fname}.f32", a)
        w[f"{p}.{wname}.weight"] = a

    # Inputs with some structure (a slowly drifting component) so indexer scores differ in a meaningful way.
    base = rng.standard_normal(H).astype(np.float32)
    x = (rng.standard_normal((o.tokens, H)) + 0.5 * base).astype(np.float32)
    m = R.RefModel(cfg, R.DictWeights(w))
    st = R.LayerState()
    T0 = min(32, o.tokens)
    ys = [m.attention(3, x[:T0], st, 0)] + [m.attention(3, x[t : t + 1], st, t) for t in range(T0, o.tokens)]
    y = np.concatenate(ys).astype(np.float32)
    cfg_full = R.Config(**{**cfg.__dict__, "indexer_budget": 1 << 20})
    m_full = R.RefModel(cfg_full, R.DictWeights(w))
    y_full = m_full.attention(3, x, R.LayerState(), 0)
    sparse_effect = float(np.abs(y - y_full).max() / np.abs(y_full).max())
    print(f"budget {o.budget} vs full attention: max rel diff {sparse_effect:.3f} (selection is active if > 0)")
    save("x.f32", x)
    save("y.f32", y)
    meta = {"tokens": o.tokens, "budget": o.budget, "ratio": cfg.indexer_compress_ratio, "theta": cfg.rope_theta,
            "rot": cfg.rotary_dim}
    json.dump(meta, open(os.path.join(o.out, "meta.json"), "w"), indent=1)
    print(f"wrote {o.out}: T={o.tokens}, budget {o.budget}, |y| rms {np.sqrt(np.mean(y ** 2)):.4f}")


if __name__ == "__main__":
    main()
