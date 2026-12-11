r"""End-to-end test of tools/export_weights.py on a small fake Qwen4-shaped checkpoint.

Run: python tests\tools\test_export_small.py   (numpy only)
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import q4nx  # noqa: E402

rng = np.random.default_rng(5)
LM = "model.language_model."
H, I, E, L, V, ND = 2048, 512, 4, 2, 64, 128


def bf16(a):
    return q4nx.f32_to_bf16_bits(np.asarray(a, np.float32))


tensors = {}
for l in range(L):
    tensors[f"{LM}layers.{l}.mlp.experts.gate_up_proj"] = bf16(rng.standard_normal((E, 2 * I, H)) * 0.02)
    tensors[f"{LM}layers.{l}.mlp.experts.down_proj"] = bf16(rng.standard_normal((E, H, I)) * 0.02)
    tensors[f"{LM}layers.{l}.mlp.gate.weight"] = bf16(rng.standard_normal((E, H)) * 0.02)
    tensors[f"{LM}layers.{l}.linear_attn.out_proj.weight"] = bf16(rng.standard_normal((H, 4096)) * 0.02)
    tensors[f"{LM}layers.{l}.linear_attn.A_log"] = rng.standard_normal(32).astype(np.float32)
    tensors[f"{LM}layers.{l}.attn_hyper_connection.hc_norm.weight"] = bf16(rng.standard_normal(4 * H))
tensors[f"{LM}embed_tokens.weight"] = bf16(rng.standard_normal((V, H)))
tensors["lm_head.weight"] = bf16(rng.standard_normal((V, H)) * 0.02)
shard_rows = [70, 70, 70, 33]
for i, r in enumerate(shard_rows):
    tensors[f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = bf16(rng.standard_normal((r, ND)) * 0.05)
tensors[f"{LM}layers.1.ple.ple_embedding.layer_multipliers"] = np.array([3, 5, 7], np.int64)
tensors[f"{LM}layers.1.ple.ple_embedding.ngram_heads_offsets"] = np.array([0, 100], np.int64)
tensors[f"{LM}layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = np.array([100, 143], np.int64)
tensors["model.visual.blocks.0.attn.qkv.weight"] = bf16(np.zeros((32, 256)))

DT = {np.dtype(np.uint16): "BF16", np.dtype(np.float32): "F32", np.dtype(np.int64): "I64"}
tmp = tempfile.mkdtemp()
ck_dir, out_dir = os.path.join(tmp, "ck"), os.path.join(tmp, "out")
os.makedirs(ck_dir)
names = list(tensors)
files = {"model-00001-of-00002.safetensors": names[: len(names) // 2], "model-00002-of-00002.safetensors": names[len(names) // 2 :]}
weight_map = {}
for fname, ns in files.items():
    hdr, off, blobs = {}, 0, []
    for n in ns:
        a = np.ascontiguousarray(tensors[n])
        hdr[n] = {"dtype": DT[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
        blobs.append(a.tobytes())
        weight_map[n] = fname
    hb = json.dumps(hdr).encode()
    with open(os.path.join(ck_dir, fname), "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
json.dump({"weight_map": weight_map}, open(os.path.join(ck_dir, "model.safetensors.index.json"), "w"))
cfg = {"num_hidden_layers": L, "num_experts": E, "hidden_size": H, "moe_intermediate_size": I, "split_ngram_parts": 4}
json.dump({"text_config": cfg}, open(os.path.join(ck_dir, "config.json"), "w"))

r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "export_weights.py"), ck_dir, out_dir, "--check"],
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-3000:])
assert r.returncode == 0
hdr = json.load(open(os.path.join(out_dir, "header.json")))
rd = lambda f: np.fromfile(os.path.join(out_dir, f), np.uint8)  # noqa: E731
core, experts, embed, ngram = rd("core.bin"), rd("experts.bin"), rd("embed.bin"), rd("ngram.bin")
f32 = q4nx.bf16_bits_to_f32


def rel(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b**2)))


# experts: layer 1, expert 2, each part
ex = hdr["experts"]
base = (1 * E + 2) * ex["expert_bytes"]
for p, src in zip(ex["parts"], [tensors[f"{LM}layers.1.mlp.experts.gate_up_proj"][2, :I],
                                tensors[f"{LM}layers.1.mlp.experts.gate_up_proj"][2, I:],
                                tensors[f"{LM}layers.1.mlp.experts.down_proj"][2]]):
    blk = experts[base + p["offset"]: base + p["offset"] + p["nbytes"]]
    e = rel(q4nx.dequantize(*q4nx.unpack(blk, *p["shape"])), f32(src))
    assert e < 0.12, (p["name"], e)
    print("expert", p["name"], "err", round(e, 4))
# core: q4nx matrix, bf16 router, f32 raw, visual skipped
t = hdr["tensors"]
o = t[f"{LM}layers.0.linear_attn.out_proj.weight"]
assert o["format"] == "q4nx" and o["offset"] % 4096 == 0
e = rel(q4nx.dequantize(*q4nx.unpack(core[o["offset"]:o["offset"] + o["nbytes"]], *o["shape"])),
        f32(tensors[f"{LM}layers.0.linear_attn.out_proj.weight"]))
print("core q4nx err", round(e, 4))
g = t[f"{LM}layers.0.mlp.gate.weight"]
assert g["format"] == "bf16" and (core[g["offset"]:g["offset"] + g["nbytes"]].view(np.uint16).reshape(E, H) == tensors[f"{LM}layers.0.mlp.gate.weight"]).all()
a = t[f"{LM}layers.1.linear_attn.A_log"]
assert (core[a["offset"]:a["offset"] + a["nbytes"]].view(np.float32) == tensors[f"{LM}layers.1.linear_attn.A_log"]).all()
assert not any("visual" in k for k in t)
# embed raw rows
em = hdr["embed"]
assert (embed[em["offset"]:].view(np.uint16)[: V * H].reshape(V, H) == tensors[f"{LM}embed_tokens.weight"]).all()
# ngram: every id decodes back within int8 error
ng = hdr["ngram"]
allrows = np.concatenate([f32(tensors[f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"]) for i in range(4)])
assert ng["rows"] == len(allrows), (ng["rows"], len(allrows))
for i in [0, 30, 31, 32, 61, 62, 150, len(allrows) - 1]:
    page, slot = divmod(i, ng["records_per_page"])
    at = page * 4096 + slot * ng["record_bytes"]
    q = ngram[at:at + ND].view(np.int8).astype(np.float32)
    s = f32(ngram[at + ND:at + ND + 2].view(np.uint16))[0]
    err = np.abs(q * s - allrows[i]).max()
    assert err <= s * 0.51 + 1e-6, (i, err, s)
assert ng["layer_multipliers"] == [3, 5, 7]
print("ALL OK")
shutil.rmtree(tmp)
