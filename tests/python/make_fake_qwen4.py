"""A small random Qwen4 checkpoint at the real layer widths, for end-to-end engine tests.

Real config (hidden 2048, 4 hyper-connection streams, GDN / QSA / MoE / PLE sizes) except:
4 layers (3 GDN + 1 QSA), 16 experts, vocab 1024, a small n-gram table, EOS = 1, and a small
indexer budget so top-k selection is active within a short prompt. Written in the original
safetensors layout (bf16, model.language_model. prefix, n-gram table in shards), so it goes
through tools/export_weights.py exactly like the real model.

  python make_fake_qwen4.py <out dir> [--budget 16] [--experts 16] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import ref_model as R  # noqa: E402
import test_ref_model as T  # noqa: E402

DEFAULT_CONFIG = "models/triskelor/qwen4-35b-a3b/config.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args()
    full = json.load(open(o.config))
    c = dict(full.get("text_config", full))
    c.update({
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_experts": o.experts,
        "vocab_size": 1024,
        "ngram_vocab_size_base": 1000,
        "split_ngram_parts": 4,
        "eos_token_id": 1,
        "bos_token_id": 1,
        "indexer_budget": o.budget,
    })
    cfg = R.Config.from_dict(c)
    w = T.random_weights(cfg, seed=o.seed)
    m0 = R.RefModel(cfg, R.DictWeights({}))
    for L in range(cfg.num_hidden_layers):
        if cfg.ple_index(L) is not None:
            meta = m0.ple_meta(L)
            pe = f"layers.{L}.ple.ple_embedding"
            w[f"{pe}.layer_multipliers"] = meta["mult"]
            w[f"{pe}.ngram_heads_vocab_sizes"] = meta["sizes"]
            w[f"{pe}.ngram_heads_offsets"] = meta["offsets"]
    T.write_checkpoint(o.out, w, c, ngram_shards=c["split_ngram_parts"])
    n = sum(v.size for v in w.values())
    print(f"wrote {o.out}: {n / 1e6:.0f}M parameters, {cfg.num_hidden_layers} layers, {o.experts} experts")


if __name__ == "__main__":
    main()
