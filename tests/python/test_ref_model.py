"""Tests for tools/ref_model.py on a tiny random Qwen4 config.

  python test_ref_model.py            numpy only: chunked prefill == token-by-token decode
  python test_ref_model.py --hf       also compare against transformers' Qwen4MoeTextModel
                                      (needs torch + a transformers with models/qwen4_moe)

The tiny config keeps every feature of the real one: hyper-connections (4 streams),
DeltaNet + QSA layers, an indexer budget small enough that top-k group selection
and the tail actually kick in, MoE with a shared expert, and a PLE layer.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import ref_model as R  # noqa: E402

TINY = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "vocab_size": 160,
    "rms_norm_eps": 1e-6,
    "hc_count": 4,
    "hc_lowrank": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "hidden_act": "silu",
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 8,
    "seed": 0,
    "eos_token_id": 1,
    "bos_token_id": 1,
    "pad_token_id": None,
    "tie_word_embeddings": False,
    "attention_bias": False,
}


def random_weights(cfg: R.Config, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    H, S = cfg.hidden_size, cfg.hc_count
    d = {}

    def mat(name, n, k, s=None):
        d[name] = (rng.standard_normal((n, k)) * (s or 1 / np.sqrt(k))).astype(np.float32)

    def vec(name, n, s=0.1):
        d[name] = (rng.standard_normal(n) * s).astype(np.float32)

    def hc(p, combine=True):
        vec(f"{p}.hc_norm.weight", S * H)
        mat(f"{p}.input_mix_weight_down.weight", cfg.hc_lowrank, S * H)
        mat(f"{p}.input_mix_weight_up.weight", S * H, cfg.hc_lowrank)
        if combine:
            mat(f"{p}.block_inject_weight.weight", S, S * H)

    mat("embed_tokens.weight", cfg.vocab_size, H, 1.0)
    mat("lm_head.weight", cfg.vocab_size, H)
    hc("hyper_connection_mixer", combine=False)
    for L in range(cfg.num_hidden_layers):
        p = f"layers.{L}"
        hc(f"{p}.attn_hyper_connection")
        hc(f"{p}.mlp_hyper_connection")
        if cfg.layer_types[L] == "linear_attention":
            a = f"{p}.linear_attn"
            kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            mat(f"{a}.in_proj_qkv.weight", 2 * kd + vd, H)
            mat(f"{a}.in_proj_z.weight", vd, H)
            mat(f"{a}.in_proj_a.weight", cfg.linear_num_value_heads, H)
            mat(f"{a}.in_proj_b.weight", cfg.linear_num_value_heads, H)
            d[f"{a}.conv1d.weight"] = (rng.standard_normal((2 * kd + vd, 1, cfg.linear_conv_kernel_dim)) * 0.5).astype(np.float32)
            d[f"{a}.dt_bias"] = np.ones(cfg.linear_num_value_heads, np.float32)
            d[f"{a}.A_log"] = np.log(rng.uniform(1, 16, cfg.linear_num_value_heads)).astype(np.float32)
            d[f"{a}.norm.weight"] = (1 + rng.standard_normal(cfg.linear_value_head_dim) * 0.1).astype(np.float32)
            mat(f"{a}.out_proj.weight", H, vd)
        else:
            a = f"{p}.self_attn"
            D = cfg.head_dim
            mat(f"{a}.q_proj.weight", cfg.num_attention_heads * D * 2, H)
            mat(f"{a}.k_proj.weight", cfg.num_key_value_heads * D, H)
            mat(f"{a}.v_proj.weight", cfg.num_key_value_heads * D, H)
            mat(f"{a}.o_proj.weight", H, cfg.num_attention_heads * D)
            vec(f"{a}.q_norm.weight", D)
            vec(f"{a}.k_norm.weight", D)
            Di = cfg.indexer_head_dim
            mat(f"{a}.indexer.index_qk_proj.weight", (cfg.indexer_n_heads + cfg.indexer_kv_heads) * Di, H)
            vec(f"{a}.indexer.q_layernorm.weight", Di)
            vec(f"{a}.indexer.k_layernorm.weight", Di)
        m = f"{p}.mlp"
        I, E = cfg.moe_intermediate_size, cfg.num_experts
        mat(f"{m}.gate.weight", E, H, 0.5)
        d[f"{m}.experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I, H)) / np.sqrt(H)).astype(np.float32)
        d[f"{m}.experts.down_proj"] = (rng.standard_normal((E, H, I)) / np.sqrt(I)).astype(np.float32)
        Is = cfg.shared_expert_intermediate_size
        mat(f"{m}.shared_expert.gate_proj.weight", Is, H)
        mat(f"{m}.shared_expert.up_proj.weight", Is, H)
        mat(f"{m}.shared_expert.down_proj.weight", H, Is)
        mat(f"{m}.shared_expert_gate.weight", 1, H)
        if cfg.ple_index(L) is not None:
            q = f"{p}.ple"
            m_ = R.RefModel(cfg, R.DictWeights({}))
            meta = m_.ple_meta(L)
            heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
            total = int(meta["sizes"].sum())
            div = cfg.make_ngram_vocab_size_divisible_by
            rows = -(-total // div) * div
            mat(f"{q}.ple_embedding.ngram_embedding.weight", rows, cfg.ple_embed_dim // heads, 1.0)
            mat(f"{q}.key_proj.weight", S * H, cfg.ple_embed_dim)
            mat(f"{q}.value_proj.weight", H, cfg.ple_embed_dim)
            vec(f"{q}.norm_key.weight", S * H)
            vec(f"{q}.norm_query.weight", S * H)
            vec(f"{q}.norm_conv.weight", S * H)
            d[f"{q}.conv1d.weight"] = (rng.standard_normal((S * H, 1, cfg.ple_conv_kernel_size)) * 0.5).astype(np.float32)
    return d


def token_ids(cfg, n=27, seed=1):
    rng = np.random.default_rng(seed)
    ids = rng.integers(2, cfg.vocab_size, n)
    ids[11] = cfg.eos_token_id  # exercise the n-gram segment reset
    return ids.tolist()


def rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def test_chunk_vs_step(cfg, w):
    ids = token_ids(cfg)
    m = R.RefModel(cfg, R.DictWeights(w))
    full = m.forward(ids, m.new_state())
    st = m.new_state()
    split = [m.forward(ids[:5], st)]  # a prefill chunk, then single-token decode
    for t in ids[5:]:
        split.append(m.forward([t], st))
    step = np.concatenate(split)
    e = rel(step, full)
    print(f"chunked vs step-by-step: max rel diff {e:.2e}", "OK" if e < 1e-5 else "FAIL")
    return e < 1e-5


def test_vs_hf(cfg_dict, cfg):
    import torch
    from transformers.models.qwen4_moe import configuration_qwen4_moe as C
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    torch.manual_seed(0)
    hcfg = C.Qwen4MoeTextConfig(**cfg_dict)
    hcfg._attn_implementation = "eager"
    model = M.Qwen4MoeTextModel(hcfg).float().eval()
    head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    with torch.no_grad():  # random non-trivial values for the zero/one-initialised parameters
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if n.endswith("norm.weight") or "layernorm" in n or n.endswith("hc_norm.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1 + (1.0 if n.endswith("linear_attn.norm.weight") else 0.0))
            elif p.ndim >= 2 and float(p.abs().max()) == 0:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
    sd = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    sd["lm_head.weight"] = head.weight.detach().numpy()
    ids = token_ids(cfg)

    hs = {}
    hooks = [model.layers[i].register_forward_hook(lambda mod, inp, out, i=i: hs.__setitem__(i, out.detach().numpy()))
             for i in range(cfg.num_hidden_layers)]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
        hf_logits = head(out)[0].numpy()
    for h in hooks:
        h.remove()

    mine = {}
    m = R.RefModel(cfg, R.DictWeights(sd))
    logits = m.forward(ids, m.new_state(), trace=lambda n, L, a: mine.__setitem__((n, L), a))
    ok = True
    for i in range(cfg.num_hidden_layers):
        e = rel(mine[("layer_out", i)], hs[i][0])
        ok &= e < 1e-4
        print(f"  layer {i} ({cfg.layer_types[i]}): max rel diff {e:.2e}")
    e = rel(logits, hf_logits)
    ok &= e < 1e-4
    print(f"vs transformers: logits max rel diff {e:.2e}", "OK" if ok else "FAIL")

    # decode path of transformers (with cache) vs our step-by-step
    with torch.no_grad():
        cache_out = model(input_ids=torch.tensor([ids[:5]]), use_cache=True)
        cache = cache_out.past_key_values if hasattr(cache_out, "past_key_values") else cache_out.cache
        steps = [head(cache_out.last_hidden_state)[0].numpy()]
        for t in ids[5:]:
            o = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
            steps.append(head(o.last_hidden_state)[0].numpy())
    e = rel(np.concatenate(steps), hf_logits)
    print(f"transformers cached decode vs full: {e:.2e}")
    return ok


def write_checkpoint(path, w, cfg_dict, ngram_shards=3):
    """A bf16 checkpoint laid out like the real one (2 files, model.language_model. prefix,
    lm_head at top level, n-gram table split into shard_<i>)."""
    import json
    import struct

    from q4nx import bf16_bits_to_f32, f32_to_bf16_bits

    os.makedirs(path, exist_ok=True)
    tensors, rounded = {}, {}
    for k, v in w.items():
        name = k if k == "lm_head.weight" else "model.language_model." + k
        if k.endswith("ngram_embedding.weight"):
            for i, part in enumerate(np.array_split(v, ngram_shards)):
                tensors[name.replace(".weight", f".shard_{i}.weight")] = ("BF16", f32_to_bf16_bits(part))
            rounded[k] = bf16_bits_to_f32(f32_to_bf16_bits(v))
        elif v.dtype.kind == "i":
            tensors[name] = ("I64", v.astype(np.int64))
            rounded[k] = v
        else:
            tensors[name] = ("BF16", f32_to_bf16_bits(v))
            rounded[k] = bf16_bits_to_f32(tensors[name][1])
    names = sorted(tensors)
    files = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    wmap = {}
    for fname, ns in files.items():
        hdr, blobs, off = {}, [], 0
        for n in ns:
            dt, a = tensors[n]
            b = np.ascontiguousarray(a).tobytes()
            hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
            blobs.append(b)
            off += len(b)
            wmap[n] = fname
        hj = json.dumps(hdr).encode()
        hj += b" " * (-len(hj) % 8)
        with open(os.path.join(path, fname), "wb") as f:
            f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wmap}, f)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"text_config": cfg_dict}, f)
    return rounded


def test_checkpoint_and_cli(cfg, w):
    """HFWeights on a bf16 sharded checkpoint == DictWeights on bf16-rounded weights; golden CLI runs."""
    import json
    import subprocess
    import tempfile

    tmp = tempfile.mkdtemp(prefix="qwen4_tiny_")
    ck = os.path.join(tmp, "ckpt")
    m0 = R.RefModel(cfg, R.DictWeights({}))
    for L in range(cfg.num_hidden_layers):  # store the n-gram buffers like the real checkpoint
        if cfg.ple_index(L) is not None:
            meta = m0.ple_meta(L)
            pe = f"layers.{L}.ple.ple_embedding"
            w = dict(w, **{f"{pe}.layer_multipliers": meta["mult"], f"{pe}.ngram_heads_vocab_sizes": meta["sizes"],
                           f"{pe}.ngram_heads_offsets": meta["offsets"]})
    rounded = write_checkpoint(ck, w, TINY)
    ids = token_ids(cfg)
    a = R.RefModel(cfg, R.HFWeights(ck)).forward(ids, R.State(layers=[R.LayerState() for _ in range(cfg.num_hidden_layers)]))
    mr = R.RefModel(cfg, R.DictWeights(rounded))
    b = mr.forward(ids, mr.new_state())
    e = rel(a, b)
    ok = e < 1e-6
    print(f"HFWeights (bf16, sharded n-gram) vs DictWeights: {e:.2e}", "OK" if ok else "FAIL")

    out = os.path.join(tmp, "golden")
    tool = os.path.join(HERE, "..", "..", "tools", "ref_model.py")
    r = subprocess.run([sys.executable, tool, ck, "--ids", ",".join(map(str, ids[:20])), "--out", out,
                        "--decode", "3", "--layers", "1,3"], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        return False
    man = json.load(open(os.path.join(out, "manifest.json")))
    f = next(x for x in man["steps"][0]["files"] if x["name"] == "logits")
    lg = np.fromfile(os.path.join(out, f["file"]), "<f4").reshape(f["shape"])
    e2 = rel(lg, a[:20])
    layer_files = {x["layer"] for s in man["steps"] for x in s["files"]} - {-1}
    ok2 = e2 < 1e-6 and len(man["steps"]) == 4 and layer_files == {1, 3}
    print(f"golden CLI: {len(man['steps'])} steps, {sum(len(s['files']) for s in man['steps'])} files, "
          f"prefill logits diff {e2:.2e}", "OK" if ok2 else "FAIL")
    return ok and ok2


def main():
    cfg = R.Config.from_dict(TINY)
    w = random_weights(cfg)
    ok = test_chunk_vs_step(cfg, w)
    ok &= test_checkpoint_and_cli(cfg, w)
    if "--hf" in sys.argv:
        ok &= test_vs_hf(TINY, cfg)
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
