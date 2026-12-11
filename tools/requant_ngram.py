"""requant_ngram.py - write the PLE n-gram table as "nl4": 4-bit codes on a fixed non-uniform
16-level codebook, one bf16 scale per row (value = codebook[code] * scale).

Record: 64 bytes of codes (element 2j in the low nibble of byte j, 2j+1 in the high one) then the
bf16 scale = 66 bytes, 62 records per 4 KiB page (the int8 table: 130 bytes, 31 per page). The
codebook is fitted (Lloyd-Max with a per-row scale search) on one shard and stored in the header.

  python requant_ngram.py <checkpoint> <.myllm dir> [--out ngram.nl4.bin] [--workers 12]

Writes <dir>/<out> and <dir>/header_ngram4.json (header.json with files.ngram and ngram changed);
header.json itself is not touched.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4nx  # noqa: E402
from export_weights import LM, Checkpoint  # noqa: E402

PAGE = 4096
FACTORS = np.linspace(0.5, 1.0, 26)


def bf(x):
    return q4nx.bf16_bits_to_f32(q4nx.f32_to_bf16_bits(x))


def fit_codebook(x: np.ndarray, iters: int = 6) -> np.ndarray:
    u = (x / np.maximum(np.abs(x).max(1, keepdims=True), 1e-30)).ravel()
    cb = np.quantile(u, (np.arange(16) + 0.5) / 16)
    for _ in range(40):  # Lloyd-Max at scale = absmax
        idx = np.searchsorted((cb[1:] + cb[:-1]) / 2, u)
        cb = np.array([u[idx == i].mean() for i in range(16)])
    am = np.maximum(np.abs(x).max(1), 1e-30)
    for _ in range(iters):  # alternate: best scale per row, then the codebook for those scales
        mids = (cb[1:] + cb[:-1]) / 2
        be = None
        for f in FACTORS:
            s = am * f
            idx = np.searchsorted(mids, x / s[:, None])
            e = ((cb[idx] * s[:, None] - x) ** 2).sum(1)
            if be is None:
                be, bs, bi = e, s, idx
            else:
                b = e < be
                be, bs, bi = np.where(b, e, be), np.where(b, s, bs), np.where(b[:, None], idx, bi)
        v, i2, w2 = (x / bs[:, None]).ravel(), bi.ravel(), np.repeat(bs**2, x.shape[1])
        cb = np.sort(np.array([(v[i2 == i] * w2[i2 == i]).sum() / max(w2[i2 == i].sum(), 1e-30) for i in range(16)]))
    return cb.astype(np.float32)


def quant_rows(xb: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """bf16 bits [R, D] -> records uint8 [R, D/2 + 2]."""
    x = q4nx.bf16_bits_to_f32(xb).astype(np.float32)
    mids = (cb[1:] + cb[:-1]) / 2
    am = np.maximum(np.abs(x).max(1), 1e-30)
    be = None
    for f in FACTORS:
        sb = q4nx.f32_to_bf16_bits(am * f)
        s = q4nx.bf16_bits_to_f32(sb)
        idx = np.searchsorted(mids, x / s[:, None])
        e = ((cb[idx] * s[:, None] - x) ** 2).sum(1)
        if be is None:
            be, bsb, bi = e, sb, idx
        else:
            b = e < be
            be, bsb, bi = np.where(b, e, be), np.where(b, sb, bsb), np.where(b[:, None], idx, bi)
    zero = np.abs(x).max(1) == 0
    bsb = np.where(zero, 0, bsb)
    bi = np.where(zero[:, None], np.abs(cb).argmin(), bi).astype(np.uint8)
    codes = bi[:, 0::2] | (bi[:, 1::2] << 4)
    return np.concatenate([codes, bsb.astype("<u2").view(np.uint8).reshape(-1, 2)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("myllm")
    ap.add_argument("--out", default="ngram.nl4.bin")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=65536)
    o = ap.parse_args()

    ck = Checkpoint(o.checkpoint)
    h = json.load(open(os.path.join(o.myllm, "header.json")))
    g = dict(h["ngram"])
    shard_re = re.compile(r"ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    shards = sorted(((int(m.group(1)), n) for n in ck.weight_map
                     if n.startswith(f"{LM}layers.") and (m := shard_re.search(n))), key=lambda x: x[0])
    assert len(shards) == g["shards"], (len(shards), g["shards"])
    dim = g["dim"]
    rec = dim // 2 + 2
    per = PAGE // rec
    pad = PAGE - per * rec

    t0 = time.time()
    cb = fit_codebook(q4nx.bf16_bits_to_f32(ck.raw(shards[0][1]))[:100000].astype(np.float32))
    print("codebook", np.round(cb, 4).tolist(), f"({time.time() - t0:.0f} s)", flush=True)

    path = os.path.join(o.myllm, o.out)
    rows = 0
    carry = np.empty((0, rec), np.uint8)
    err_num = err_den = 0.0
    with open(path, "wb") as f, cf.ProcessPoolExecutor(o.workers) as pool:
        for si, (_, name) in enumerate(shards):
            raw = np.ascontiguousarray(ck.raw(name))
            parts = [raw[r:r + o.chunk] for r in range(0, len(raw), o.chunk)]
            recs = np.concatenate(list(pool.map(quant_rows, parts, [cb] * len(parts))))
            if si % 32 == 0:  # error on a sample
                xs = q4nx.bf16_bits_to_f32(raw[:20000]).astype(np.float64)
                r = recs[:20000]
                codes = np.stack([r[:, :dim // 2] & 15, r[:, :dim // 2] >> 4], 2).reshape(len(r), dim)
                sc = q4nx.bf16_bits_to_f32(r[:, dim // 2:].copy().view("<u2").reshape(-1))
                y = cb[codes] * sc[:, None]
                err_num += ((y - xs) ** 2).sum()
                err_den += (xs ** 2).sum()
            rows += len(raw)
            x = np.concatenate([carry, recs])
            last = si == len(shards) - 1
            full = len(x) // per * per
            if last and full < len(x):
                x = np.concatenate([x, np.zeros((per - len(x) % per, rec), np.uint8)])
                full = len(x)
            body, carry = x[:full], x[full:]
            pages = body.reshape(-1, per * rec)
            f.write(np.concatenate([pages, np.zeros((len(pages), pad), np.uint8)], axis=1).tobytes())
            if si % 8 == 0:
                print(f"  shard {si + 1}/{len(shards)}  {time.time() - t0:.0f} s", flush=True)
    size = os.path.getsize(path)
    assert rows == g["rows"], (rows, g["rows"])
    g.update({"file": o.out, "format": "nl4", "record_bytes": rec, "records_per_page": per,
              "record": "uint8[dim/2] codes (element 2j low nibble, 2j+1 high) then bf16 scale; "
                        "value = codebook[code] * scale",
              "codebook": [float(v) for v in cb]})
    h["ngram"] = g
    h["files"]["ngram"] = {"file": o.out, "bytes": size}
    json.dump(h, open(os.path.join(o.myllm, "header_ngram4.json"), "w"), indent=1)
    print(f"wrote {path}: {size / 1e9:.2f} GB, {rows} rows, sample rel rms err "
          f"{np.sqrt(err_num / err_den):.4f}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
