"""Golden data for the C++ MoE layer (tests/test_moe.cpp) at the real Qwen4 matrix sizes.

Real hidden / intermediate sizes and top-8, but fewer experts (default 32 instead of 256)
to keep the float reference small. experts.bin uses the layout of the export
(per expert: gate | up | down, q4nx, 1,966,080 bytes). Reference = ref_model.moe on the
dequantized weights; the chosen experts and weights are saved too.

  python make_moe_golden.py <out dir> [--tokens 24] [--experts 32]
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
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    cfg = R.Config.from_dict(json.load(open(o.config)))
    cfg.num_experts = o.experts
    rng = np.random.default_rng(o.seed)
    H, I, E, Is = cfg.hidden_size, cfg.moe_intermediate_size, o.experts, cfg.shared_expert_intermediate_size
    os.makedirs(o.out, exist_ok=True)

    def save(name, a):
        np.ascontiguousarray(a).tofile(os.path.join(o.out, name))

    def q4(n, k):
        f = rng.standard_normal((n, k)).astype(np.float32) / np.sqrt(k)
        blocks = q4nx.quantize_pack(f)
        return blocks, q4nx.dequantize(*q4nx.unpack(blocks, n, k))

    p = "layers.0.mlp"
    gu = np.empty((E, 2 * I, H), np.float32)
    dn = np.empty((E, H, I), np.float32)
    with open(os.path.join(o.out, "experts.bin"), "wb") as f:
        for e in range(E):
            bg, gu[e, :I] = q4(I, H)
            bu, gu[e, I:] = q4(I, H)
            bd, dn[e] = q4(H, I)
            f.write(bg.tobytes() + bu.tobytes() + bd.tobytes())
    w = {f"{p}.experts.gate_up_proj": gu, f"{p}.experts.down_proj": dn}
    router = q4nx.f32_to_bf16_bits(rng.standard_normal((E, H)).astype(np.float32) * (2.0 / np.sqrt(H)))
    save("router.bf16", router.astype("<u2"))
    w[f"{p}.gate.weight"] = q4nx.bf16_bits_to_f32(router)
    for fname, wname, n, k in (("sh_gate", "gate_proj", Is, H), ("sh_up", "up_proj", Is, H), ("sh_down", "down_proj", H, Is)):
        b, deq = q4(n, k)
        save(f"{fname}.q4nx", b)
        w[f"{p}.shared_expert.{wname}.weight"] = deq
    sg = q4nx.f32_to_bf16_bits(rng.standard_normal((1, H)).astype(np.float32) / np.sqrt(H))
    save("sh_gate_w.bf16", sg.astype("<u2"))
    w[f"{p}.shared_expert_gate.weight"] = q4nx.bf16_bits_to_f32(sg)

    x = rng.standard_normal((o.tokens, H)).astype(np.float32)
    m = R.RefModel(cfg, R.DictWeights(w))
    ys, ids, tws = [], [], []
    for t in range(o.tokens):  # one token at a time to record its routing
        ys.append(m.moe(0, x[t : t + 1]))
        ids.append(m.last_routing[0][0])
        tws.append(m.last_routing[1][0])
    save("x.f32", x)
    save("y.f32", np.concatenate(ys).astype(np.float32))
    save("topk_ids.i32", np.array(ids, np.int32))
    save("topk_w.f32", np.array(tws, np.float32))
    json.dump({"tokens": o.tokens, "experts": E, "topk": cfg.num_experts_per_tok, "inter": I, "shared_inter": Is},
              open(os.path.join(o.out, "meta.json"), "w"), indent=1)
    print(f"wrote {o.out}: T={o.tokens}, E={E}, distinct experts used {len(np.unique(ids))}")


if __name__ == "__main__":
    main()
