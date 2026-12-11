"""q4nx packing (numpy only), bit-compatible with mlir-aie's q4nx kernels.

A block holds M_TILE=32 out-features (n) by K_TILE=256 in-features (k), 5120 bytes:
  bf16 scales [k//32, n]  (8 x 32, little endian)
  bf16 minima [k//32, n]
  4-bit codes [n//16, k, n%16], two per byte, lower index in the low nibble
weight[n, k] = min[k//32, n] + scale[k//32, n] * code[k, n]          (asymmetric, group 32)

See mlir-aie python/iron/kernels/quant.py (q4nx_unpack) for the reference layout.

A matrix W[N, K] is stored as a grid of blocks in canonical order: block (nb, kb)
at index nb * (K // 256) + kb ("row-block major"). A core that owns 32 outputs
streams its K//256 blocks contiguously; designs that interleave several cores'
blocks per DMA (e.g. qgemv rows>1) use strided access patterns over this order.
"""

from __future__ import annotations

import numpy as np

M_TILE, K_TILE, GROUP = 32, 256, 32
BLOCK_BYTES = M_TILE * K_TILE // 2 + 4 * M_TILE * K_TILE // GROUP  # 5120
GROUPS = K_TILE // GROUP  # 8


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 to bf16 (round to nearest even), returning uint16 bit patterns."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def f32_to_bf16_floor_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 to bf16 toward -inf, returning uint16 bit patterns."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    trunc = u >> np.uint32(16)
    neg_inexact = ((u >> np.uint32(31)) == 1) & ((u & np.uint32(0xFFFF)) != 0)
    return (trunc + neg_inexact.astype(np.uint32)).astype(np.uint16)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize(w: np.ndarray):
    """Quantize W[N, K] (float32) to codes uint8 [N, K] and bf16 bit scales/mins [N, K//32].

    Asymmetric per (row, group of 32): min and (max-min)/15, both rounded to bf16 first,
    codes computed against the rounded values so the stored parameters are what the
    kernel uses.
    """
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    g = w.reshape(n, k // GROUP, GROUP)
    lo = g.min(axis=-1)
    hi = g.max(axis=-1)
    mins_b = f32_to_bf16_floor_bits(lo)  # rounded toward -inf: codes stay >= 0
    mins_f = bf16_bits_to_f32(mins_b)
    scale = (hi - mins_f) / 15.0
    scales_b = f32_to_bf16_bits(scale)
    scales_f = bf16_bits_to_f32(scales_b)
    safe = np.where(scales_f > 0, scales_f, 1.0)
    codes = np.rint((g - mins_f[..., None]) / safe[..., None])
    codes = np.clip(codes, 0, 15).astype(np.uint8).reshape(n, k)
    return codes, scales_b, mins_b


def _ls_fit(x, l, wt):
    """Weighted least squares x ~ m + s*l per group (last axis). Returns s, m, ok."""
    sw = wt.sum(-1)
    sl = (wt * l).sum(-1)
    sl2 = (wt * l * l).sum(-1)
    sx = (wt * x).sum(-1)
    sxl = (wt * x * l).sum(-1)
    d = sw * sl2 - sl * sl
    ok = d > 0
    dd = np.where(ok, d, 1.0)
    s = (sw * sxl - sx * sl) / dd
    m = (sl2 * sx - sl * sxl) / dd
    return s, m, ok & (s > 0)


def _unbiased_fit(x, l, wt):
    """x ~ m + s*l with slope 1 of the fit against x: sum wt*(m + s*l - x)*(x - mean) = 0 and equal means.

    Least squares shrinks: the fitted values have a smaller variance than x, so every output of the
    matrix comes out a little too small, the same way in every layer. Here s = var(x) / cov(l, x)
    (weighted), so the quantized weights equal x plus noise that is uncorrelated with x.
    """
    sw = wt.sum(-1)
    xm = (wt * x).sum(-1) / sw
    lm = (wt * l).sum(-1) / sw
    xc = x - xm[..., None]
    vx = (wt * xc * xc).sum(-1)
    cl = (wt * (l - lm[..., None]) * xc).sum(-1)
    ok = cl > 0
    s = vx / np.where(ok, cl, 1.0)
    m = xm - s * lm
    return s, m, ok & (s > 0)


def _round_and_code(x, s, m):
    """Round s, m to bf16, recode x against them; returns codes, s_bits, m_bits, s_f, m_f."""
    sb, mb = f32_to_bf16_bits(s), f32_to_bf16_bits(m)
    sf, mf = bf16_bits_to_f32(sb), bf16_bits_to_f32(mb)
    safe = np.where(sf > 0, sf, 1.0)
    l = np.clip(np.rint((x - mf[..., None]) / safe[..., None]), 0, 15)
    return l, sb, mb, sf, mf


def quantize_opt(w: np.ndarray, importance: np.ndarray | None = None, nstep: int = 20, rdelta: float = 0.1,
                 weighting: str = "mse", fit: str = "ls"):
    """Like quantize(), but per group searches the scale/min that minimize the (weighted) squared error.

    Candidates (as llama.cpp make_qkx2_quants): codes from iscale = (15 + (-1 + rdelta*i)) / (max - min),
    i = 0..nstep, each refit by weighted least squares (min is free, not forced <= the group minimum),
    then s and m rounded to bf16 and the codes recomputed against the rounded values; the min-max
    quantization of quantize() is always a candidate, so the error never gets worse. One more
    least-squares refit on the winning codes at the end.
    importance: optional [K] per-input-column weights (e.g. mean x^2 of the activations); default 1.
    weighting: "mse" (every weight counts the same) or "mag" (llama.cpp q4_K without imatrix: each
    weight counts rms(group) + |w|, so large weights are kept more exactly). Multiplies importance.
    fit: "ls" (least squares, shrinks the weights slightly) or "unbiased" (see _unbiased_fit).
    Same output format as quantize().
    """
    fitter = _unbiased_fit if fit == "unbiased" else _ls_fit
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    x = w.reshape(n, k // GROUP, GROUP)
    if importance is None:
        wt = np.ones_like(x)
    else:
        wt = np.broadcast_to(np.asarray(importance, np.float32).reshape(1, k // GROUP, GROUP), x.shape)
    if weighting == "mag":
        wt = wt * (np.sqrt((x * x).mean(-1, keepdims=True)) + np.abs(x))

    def err_of(l, sf, mf):
        r = mf[..., None] + sf[..., None] * l - x
        return (wt * r * r).sum(-1)

    # baseline: min-max (quantize())
    codes0, sb0, mb0 = quantize(w)
    best_l = codes0.reshape(x.shape).astype(np.float32)
    best_sb, best_mb = sb0.copy(), mb0.copy()
    best_e = err_of(best_l, bf16_bits_to_f32(best_sb), bf16_bits_to_f32(best_mb))

    lo, hi = x.min(-1), x.max(-1)
    rng = hi - lo
    flat = rng <= 0
    rng_safe = np.where(flat, 1.0, rng)

    def consider(l, s, m, ok):
        nonlocal best_l, best_sb, best_mb, best_e
        l2, sb, mb, sf, mf = _round_and_code(x, np.where(ok, s, 1.0), np.where(ok, m, 0.0))
        e = np.where(ok, err_of(l2, sf, mf), np.inf)
        better = e < best_e
        best_e = np.where(better, e, best_e)
        best_sb = np.where(better, sb, best_sb)
        best_mb = np.where(better, mb, best_mb)
        best_l = np.where(better[..., None], l2, best_l)

    for i in range(nstep + 1):
        iscale = (15.0 - 1.0 + rdelta * i) / rng_safe
        l = np.clip(np.rint(iscale[..., None] * (x - lo[..., None])), 0, 15)
        s, m, ok = fitter(x, l, wt)
        consider(l, s, m, ok & ~flat)
    s, m, ok = fitter(x, best_l, wt)  # final refit on the winning codes
    consider(best_l, s, m, ok & ~flat)
    return best_l.astype(np.uint8).reshape(n, k), best_sb, best_mb


def dequantize(codes, scales_b, mins_b) -> np.ndarray:
    n, k = codes.shape
    s = np.repeat(bf16_bits_to_f32(scales_b), GROUP, axis=1)
    m = np.repeat(bf16_bits_to_f32(mins_b), GROUP, axis=1)
    return m + s * codes.astype(np.float32)


def pack(codes: np.ndarray, scales_b: np.ndarray, mins_b: np.ndarray, group: int = 32) -> np.ndarray:
    """Pack to blocks: returns uint8 [N//32, K//256, 5120] in canonical (nb, kb) order.
    group 64: scales / mins (given per 32, pairs equal) stored [4][32], blocks of 4608 bytes."""
    n, k = codes.shape
    gpb = K_TILE // group
    if group == 64:
        scales_b, mins_b = scales_b[:, 0::2], mins_b[:, 0::2]
    elif group != 32:
        raise ValueError(f"group {group}")
    if n % M_TILE or k % K_TILE:
        raise ValueError(f"q4nx needs N % {M_TILE} == 0 and K % {K_TILE} == 0, got {n}x{k}")
    nb, kb = n // M_TILE, k // K_TILE

    def params(p):  # [N, K//32] -> [nb, kb, 8 (k//32), 32 (n)]
        return p.reshape(nb, M_TILE, kb, gpb).transpose(0, 2, 3, 1)

    par = np.concatenate([params(scales_b), params(mins_b)], axis=2)  # [nb, kb, 2 gpb, 32] uint16
    par = par.astype("<u2").reshape(nb, kb, -1).view(np.uint8)  # [nb, kb, 1024]
    # codes [N, K] -> [nb, kb, n//16 (2), k (256), n%16 (16)]
    c = codes.reshape(nb, 2, 16, kb, K_TILE).transpose(0, 3, 1, 4, 2).reshape(nb, kb, -1)
    nib = (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)  # [nb, kb, 4096]
    return np.concatenate([par, nib], axis=2)


def unpack(blocks: np.ndarray, n: int, k: int):
    """Inverse of pack: blocks uint8 [N//32 * K//256 * 5120] -> codes, scales_b, mins_b."""
    nb, kb = n // M_TILE, k // K_TILE
    b = np.asarray(blocks, dtype=np.uint8)
    bb = b.size // (nb * kb)  # 5120, or 4608 for groups of 64 (scales / mins [4][32])
    b = b.reshape(nb, kb, bb)
    gpb = (bb - M_TILE * K_TILE // 2) // (4 * M_TILE)
    hdr = 4 * M_TILE * gpb
    par = np.ascontiguousarray(b[..., :hdr]).view("<u2").reshape(nb, kb, 2, gpb, M_TILE)
    par = np.repeat(par, GROUPS // gpb, axis=3)  # per group of 32, as the rest expects
    scales_b = par[:, :, 0].transpose(0, 3, 1, 2).reshape(n, k // GROUP).astype(np.uint16)
    mins_b = par[:, :, 1].transpose(0, 3, 1, 2).reshape(n, k // GROUP).astype(np.uint16)
    nib = b[..., hdr:]
    c = np.empty((nb, kb, 2 * nib.shape[-1]), dtype=np.uint8)
    c[..., 0::2], c[..., 1::2] = nib & 15, nib >> 4
    codes = c.reshape(nb, kb, 2, K_TILE, 16).transpose(0, 2, 4, 1, 3).reshape(n, k)
    return codes, scales_b, mins_b


def quantize_pack(w: np.ndarray, rows_per_chunk: int = 4096) -> np.ndarray:
    """Quantize and pack W[N, K] in row chunks (bounded memory). Returns uint8 bytes, canonical order."""
    w = np.asarray(w)
    n, k = w.shape
    out = np.empty((n // M_TILE, k // K_TILE, BLOCK_BYTES), dtype=np.uint8)
    step = max(M_TILE, rows_per_chunk // M_TILE * M_TILE)
    for r in range(0, n, step):
        chunk = np.asarray(w[r : r + step], dtype=np.float32)
        out[r // M_TILE : (r + len(chunk)) // M_TILE] = pack(*quantize(chunk))
    return out.reshape(-1)


def nbytes(n: int, k: int) -> int:
    return n * k // (M_TILE * K_TILE) * BLOCK_BYTES
