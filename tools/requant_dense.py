"""requant_dense.py - re-quantize the dense q4nx tensors of core.bin from the bf16 checkpoint,
activation-aware (dense imatrix from triskelor XE_IMATRIX_DENSE) and with groups of 64 (4.5 bits,
4608-byte blocks); the tensors stored as bf16 are copied unchanged.

  python requant_dense.py <checkpoint> <.myllm dir> --imatrix F [--group 64] [--lm-group 32]
         [--out core.g64.bin] [--header header_dense64.json] [--workers 12] [--nstep 20]

lm_head keeps --lm-group (32: the iGPU kernel reads 5120-byte blocks). Each tensor's entry gets
"group"; the engine reads it (Myllm::q4nx). header.json itself is not touched.
imatrix: text index "name k rows offset" + float32 data (F + ".f32"), mean x^2 per input column.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4nx  # noqa: E402
from export_weights import Checkpoint, Section, rel_rms  # noqa: E402
from requant_experts import quant  # noqa: E402

ROWS = 1024


def job(wb, imp, group, nstep):
    w = q4nx.bf16_bits_to_f32(wb).astype(np.float32)
    return q4nx.pack(*quant(w, imp, 4, group, nstep), group=group).reshape(-1)


def load_imatrix(path):
    data = np.fromfile(path + ".f32", np.float32)
    out = {}
    for line in open(path):
        name, k, rows, off = line.split()
        k, off = int(k), int(off)
        m = data[off:off + k].astype(np.float64)
        m = m / max(m.mean(), 1e-30)
        out[name] = (np.maximum(m, 1e-4).astype(np.float32), int(rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("myllm")
    ap.add_argument("--imatrix")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--lm-group", type=int, default=32)
    ap.add_argument("--out", default="core.g64.bin")
    ap.add_argument("--header", default="header_dense64.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--nstep", type=int, default=20)
    o = ap.parse_args()

    ck = Checkpoint(o.checkpoint)
    h = json.load(open(os.path.join(o.myllm, "header.json")))
    imx = load_imatrix(o.imatrix) if o.imatrix else {}
    old = np.memmap(os.path.join(o.myllm, h["files"]["core"]["file"]), np.uint8, "r")
    names = sorted((n for n, e in h["tensors"].items() if e["file"] == h["files"]["core"]["file"]),
                   key=lambda n: h["tensors"][n]["offset"])
    sec = Section(os.path.join(o.myllm, o.out))
    t0 = time.time()
    missing = []
    with cf.ProcessPoolExecutor(o.workers) as pool:
        for i, name in enumerate(names):
            e = dict(h["tensors"][name])
            if e["format"] != "q4nx":
                e["offset"] = sec.write(np.asarray(old[e["offset"]:e["offset"] + e["nbytes"]]))
            else:
                n, k = e["shape"]
                g = o.lm_group if name == "lm_head.weight" else o.group
                imp = imx.get(name, (None, 0))[0]
                if imp is None:
                    missing.append(name)
                wb = np.asarray(ck.raw(name))
                parts = [np.ascontiguousarray(wb[r:r + ROWS]) for r in range(0, n, ROWS)]
                blocks = np.concatenate(list(pool.map(job, parts, [imp] * len(parts), [g] * len(parts),
                                                      [o.nstep] * len(parts))))
                assert blocks.nbytes == n * k // (32 * 256) * (4608 if g == 64 else 5120)
                e["offset"] = sec.write(blocks)
                e["nbytes"] = int(blocks.nbytes)
                e["group"] = g
                e["quant"] = "imatrix" if imp is not None else "opt"
                if np.prod(e["shape"]) >= 8_000_000 or i % 40 == 0:  # error on large tensors, some others
                    r = min(n, 2048)
                    bb = blocks.nbytes // (n // 32 * (k // 256))
                    c, s, m = q4nx.unpack(blocks.reshape(-1)[: r // 32 * (k // 256) * bb], r, k)
                    w = q4nx.bf16_bits_to_f32(wb[:r]).astype(np.float64)
                    e["rel_rms_err"] = round(rel_rms(q4nx.dequantize(c, s, m), w), 5)
                    print(f"  [{i + 1}/{len(names)}] {name} {e['shape']} g{g} err {e['rel_rms_err']} "
                          f"(was {h['tensors'][name].get('rel_rms_err')})  {time.time() - t0:.0f} s", flush=True)
                else:
                    e.pop("rel_rms_err", None)
            e["file"] = o.out
            h["tensors"][name] = e
    info = sec.close()
    h["files"]["core"] = info
    h.setdefault("quant", {})["core"] = f"imatrix g{o.group}, lm_head g{o.lm_group}"
    json.dump(h, open(os.path.join(o.myllm, o.header), "w"), indent=1)
    print(f"wrote {o.out}: {info['bytes'] / 1e9:.3f} GB ({len(names)} tensors, no imatrix for {len(missing)}: "
          f"{missing[:6]}), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
