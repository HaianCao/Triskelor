"""Golden data for the C++ GDN layer (tests/test_gdn.cpp) at the real Qwen4 sizes.

Random weights in the export formats (q4nx for the three big projections, bf16 for
in_proj_a/b, float32 for the small parameters), and the output of ref_model.gdn on
the *dequantized* weights for T tokens (the recurrent state carries across tokens).

  python make_gdn_golden.py <out dir> [--tokens 16] [--config path/to/config.json]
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
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    cfg = R.Config.from_dict(json.load(open(o.config)))
    rng = np.random.default_rng(o.seed)
    H = cfg.hidden_size
    kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    C, Hv = 2 * kd + vd, cfg.linear_num_value_heads
    os.makedirs(o.out, exist_ok=True)

    def save(name, a):
        np.ascontiguousarray(a).tofile(os.path.join(o.out, name))

    p = "layers.0.linear_attn"
    w = {}
    for name, n, k in (("qkv", C, H), ("z", vd, H), ("out", H, vd)):
        f = rng.standard_normal((n, k)).astype(np.float32) / np.sqrt(k)
        blocks = q4nx.quantize_pack(f)
        save(f"{name}.q4nx", blocks)
        w[f"{p}.{'out_proj' if name == 'out' else 'in_proj_' + name}.weight"] = q4nx.dequantize(*q4nx.unpack(blocks, n, k))
    for name in ("a", "b"):
        bits = q4nx.f32_to_bf16_bits(rng.standard_normal((Hv, H)).astype(np.float32) / np.sqrt(H))
        save(f"{name}.bf16", bits.astype("<u2"))
        w[f"{p}.in_proj_{name}.weight"] = q4nx.bf16_bits_to_f32(bits)
    small = {
        "conv": (rng.standard_normal((C, cfg.linear_conv_kernel_dim)) * 0.5).astype(np.float32),
        "a_log": np.log(rng.uniform(1, 16, Hv)).astype(np.float32),
        "dt_bias": np.ones(Hv, np.float32),
        "norm": (1 + 0.1 * rng.standard_normal(cfg.linear_value_head_dim)).astype(np.float32),
    }
    for k_, v_ in small.items():
        save(f"{k_}.f32", v_)
    w[f"{p}.conv1d.weight"] = small["conv"].reshape(C, 1, -1)
    w[f"{p}.A_log"] = small["a_log"]
    w[f"{p}.dt_bias"] = small["dt_bias"]
    w[f"{p}.norm.weight"] = small["norm"]

    x = rng.standard_normal((o.tokens, H)).astype(np.float32)
    m = R.RefModel(cfg, R.DictWeights(w))
    st = R.LayerState()
    # two calls: a prefill chunk then single tokens, the C++ side runs token by token
    ys = [m.gdn(0, x[:4], st)] + [m.gdn(0, x[t : t + 1], st) for t in range(4, o.tokens)]
    y = np.concatenate(ys).astype(np.float32)
    save("x.f32", x)
    save("y.f32", y)
    meta = {"tokens": o.tokens, "hidden": H, "hk": cfg.linear_num_key_heads, "hv": Hv,
            "dk": cfg.linear_key_head_dim, "dv": cfg.linear_value_head_dim,
            "conv_k": cfg.linear_conv_kernel_dim, "eps": cfg.rms_norm_eps,
            "gate": cfg.output_gate_type}
    json.dump(meta, open(os.path.join(o.out, "meta.json"), "w"), indent=1)
    print(f"wrote {o.out}: T={o.tokens}, |y| rms {np.sqrt(np.mean(y ** 2)):.4f}")


if __name__ == "__main__":
    main()
