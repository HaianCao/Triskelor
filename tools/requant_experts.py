"""requant_experts.py - re-quantize experts.bin only, optionally activation-aware (imatrix) and with
fewer bits or larger groups, still in the q4nx layout (so the engine runs it unchanged).

A b-bit grid (b <= 4) with group g (a multiple of 32) is stored exactly in q4nx: codes 0..2^b-1,
the group's scale/min repeated over its 32-wide q4nx groups. That measures the quality of a
smaller format before writing kernels for it (the file stays 1,966,080 B per expert).

  python requant_experts.py <checkpoint> <base .myllm> <out .myllm> [--imatrix F] [--bits 4]
         [--group 32] [--down-bits B] [--down-group G] [--nstep 20] [--workers 14] [--check]

The out dir gets hard links to every file of the base except experts.bin (header.json copied).
imatrix: written by triskelor (XE_IMATRIX=...): per (layer, expert) mean x^2 of the gate/up input
(hidden) and of the down input (inter). Experts with few tokens are blended toward the layer mean.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4nx  # noqa: E402
from export_weights import LM, Checkpoint  # noqa: E402

BLEND_TOKENS = 32.0  # an expert's own statistics count as this many tokens of the layer mean


def quant(w: np.ndarray, imp: np.ndarray | None, bits: int, group: int, nstep: int):
    """W[N, K] f32 -> q4nx codes [N, K], scale/min bf16 bits [N, K//32] on a (bits, group) grid."""
    n, k = w.shape
    nmax = float(2**bits - 1)
    x = w.reshape(n, k // group, group)
    wt = np.ones_like(x) if imp is None else np.broadcast_to(imp.reshape(1, k // group, group), x.shape)
    lo, hi = x.min(-1), x.max(-1)

    def recode(sb, mb):
        sf, mf = q4nx.bf16_bits_to_f32(sb), q4nx.bf16_bits_to_f32(mb)
        safe = np.where(sf > 0, sf, 1.0)
        l = np.clip(np.rint((x - mf[..., None]) / safe[..., None]), 0, nmax)
        r = mf[..., None] + sf[..., None] * l - x
        return l, (wt * r * r).sum(-1)

    # min-max baseline (as q4nx.quantize: min rounded down, so codes stay >= 0)
    mb = q4nx.f32_to_bf16_floor_bits(lo)
    sb = q4nx.f32_to_bf16_bits((hi - q4nx.bf16_bits_to_f32(mb)) / nmax)
    best_l, best_e = recode(sb, mb)
    best_sb, best_mb = sb, mb
    rng = hi - lo
    flat = rng <= 0
    rng_safe = np.where(flat, 1.0, rng)

    def consider(l):
        nonlocal best_l, best_e, best_sb, best_mb
        s, m, ok = q4nx._ls_fit(x, l, wt)
        ok &= ~flat
        sb, mb = q4nx.f32_to_bf16_bits(np.where(ok, s, 1.0)), q4nx.f32_to_bf16_bits(np.where(ok, m, 0.0))
        l2, e = recode(sb, mb)
        e = np.where(ok, e, np.inf)
        b = e < best_e
        best_e = np.where(b, e, best_e)
        best_sb, best_mb = np.where(b, sb, best_sb), np.where(b, mb, best_mb)
        best_l = np.where(b[..., None], l2, best_l)

    for i in range(nstep + 1):  # llama.cpp make_qkx2_quants: rmin -1, rdelta 0.1
        iscale = (nmax - 1.0 + 0.1 * i) / rng_safe
        consider(np.clip(np.rint(iscale[..., None] * (x - lo[..., None])), 0, nmax))
    if nstep >= 0:
        consider(best_l)  # final refit on the winning codes
    rep = group // q4nx.GROUP
    return (best_l.astype(np.uint8).reshape(n, k), np.repeat(best_sb, rep, axis=1).astype(np.uint16),
            np.repeat(best_mb, rep, axis=1).astype(np.uint16))


def expert_job(gu, dn, I, imp_x, imp_h, cfg):
    bits, group, dbits, dgroup, nstep = cfg
    f = q4nx.bf16_bits_to_f32
    out = []
    for w, imp, b, g in ((gu[:I], imp_x, bits, group), (gu[I:], imp_x, bits, group), (dn, imp_h, dbits, dgroup)):
        out.append(q4nx.pack(*quant(f(w), imp, b, g, nstep)).reshape(-1))
    return np.concatenate(out).tobytes()


def load_imatrix(path):
    with open(path, "rb") as fh:
        L, E, H, I = np.frombuffer(fh.read(16), np.int32)
        cnt = np.frombuffer(fh.read(8 * L * E), np.int64).reshape(L, E).astype(np.float64)
        m = np.frombuffer(fh.read(), np.float32).reshape(L, E, H + I).astype(np.float64)
    lay = (m * cnt[..., None]).sum(1) / np.maximum(cnt.sum(1), 1)[:, None]  # [L, H+I] token-weighted
    blend = (m * cnt[..., None] + BLEND_TOKENS * lay[:, None]) / (cnt[..., None] + BLEND_TOKENS)
    hx, hh = blend[..., :H], blend[..., H:]
    hx = hx / np.maximum(hx.mean(-1, keepdims=True), 1e-30)
    hh = hh / np.maximum(hh.mean(-1, keepdims=True), 1e-30)
    return np.maximum(hx, 1e-4).astype(np.float32), np.maximum(hh, 1e-4).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--imatrix")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--down-bits", type=int)
    ap.add_argument("--down-group", type=int)
    ap.add_argument("--nstep", type=int, default=20, help="-1: min-max only")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--layers", type=int, help="only the first N layers (test)")
    o = ap.parse_args()
    cfg = (o.bits, o.group, o.down_bits or o.bits, o.down_group or o.group, o.nstep)
    import json
    with open(os.path.join(o.ckpt, "config.json")) as fh:
        c = json.load(fh)
    c = c.get("text_config", c)
    L, E, H, I = c["num_hidden_layers"], c["num_experts"], c["hidden_size"], c["moe_intermediate_size"]
    os.makedirs(o.out, exist_ok=True)
    for f in os.listdir(o.base):
        src, dst = os.path.join(o.base, f), os.path.join(o.out, f)
        if f == "experts.bin" or os.path.exists(dst):
            continue
        if f == "header.json":
            shutil.copyfile(src, dst)
        else:
            os.link(src, dst)
    imx = load_imatrix(o.imatrix) if o.imatrix else None
    ck = Checkpoint(o.ckpt)
    eb = 3 * q4nx.nbytes(I, H)
    nl = o.layers or L
    t0 = time.time()
    with open(os.path.join(o.out, "experts.bin"), "wb") as fo, cf.ProcessPoolExecutor(o.workers) as pool:
        for layer in range(nl):
            gu = ck.raw(f"{LM}layers.{layer}.mlp.experts.gate_up_proj")
            dn = ck.raw(f"{LM}layers.{layer}.mlp.experts.down_proj")
            futs = [pool.submit(expert_job, np.ascontiguousarray(gu[e]), np.ascontiguousarray(dn[e]), I,
                                None if imx is None else imx[0][layer, e], None if imx is None else imx[1][layer, e], cfg)
                    for e in range(E)]
            for fu in futs:
                b = fu.result()
                assert len(b) == eb
                fo.write(b)
            el = time.time() - t0
            print(f"[{el:7.1f}s] layer {layer + 1}/{nl}, eta {el / (layer + 1) * (nl - layer - 1) / 60:.1f} min", flush=True)
        if nl < L:  # test: copy the rest from the base
            with open(os.path.join(o.base, "experts.bin"), "rb") as fb:
                fb.seek(nl * E * eb)
                shutil.copyfileobj(fb, fo, 64 << 20)


if __name__ == "__main__":
    main()
