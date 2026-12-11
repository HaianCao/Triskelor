"""Numpy reference of the Qwen4 vision encoder (refs/qwen4/modeling_qwen4_moe.py Qwen4MoeVisionModel)
and of the image preprocessing (Qwen2VLImageProcessor: smart_resize, bicubic, (x - 0.5) / 0.5).

  pixels   [gh*16][gw*16][3] in [-1, 1], gh, gw multiples of 2 (factor 32 in pixels)
  patches  in merge order: block row, block col, row in block, col in block (2 x 2 blocks)
  x = patch_embed(patch) (Conv3d 2x16x16 over the frame repeated twice) + bilinear(pos_embed 48x48)
  27 x [x += attn(LN1 x) with 2-D RoPE (rows: dims 0..17, cols: 18..35, rotate_half over 72);
        x += fc2(gelu_tanh(fc1(LN2 x)))]
  y = fc2(gelu(fc1(concat of the 4 patches of a block of LN(x))))      [gh/2 * gw/2][2048]

Usage:
  python vision_ref.py <myllm dir> <image> [--max-pixels N] [--pixels f32 file --grid gh,gw] --out dir
writes pixels.bin (float32 [H][W][3]), embeds.bin (float32 [tokens][2048]) and grid.txt (gh gw).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

FACTOR = 32


def smart_resize(h: int, w: int, factor=FACTOR, min_pixels=65536, max_pixels=16777216):
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def load_pixels(path: str, max_pixels: int) -> np.ndarray:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    hb, wb = smart_resize(im.height, im.width, max_pixels=max_pixels)
    im = im.resize((wb, hb), Image.BICUBIC)
    return (np.asarray(im, np.float32) / 255.0 - 0.5) / 0.5


class W:
    def __init__(self, d: str):
        self.h = json.load(open(os.path.join(d, "vision.json")))
        self.m = np.memmap(os.path.join(d, "vision.bin"), dtype=np.uint8, mode="r")

    def __getitem__(self, n: str) -> np.ndarray:
        t = self.h["tensors"][n]
        cnt = int(np.prod(t["shape"]))
        r = self.m[t["offset"] : t["offset"] + 2 * cnt].view(np.uint16).astype(np.uint32) << 16
        return r.view(np.float32).reshape(t["shape"])


def layer_norm(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def gelu_erf(x):
    from math import erf

    return 0.5 * x * (1 + np.vectorize(erf, otypes=[np.float32])(x / math.sqrt(2)))


def patch_order(gh: int, gw: int):
    """(row, col) of every patch in merge order."""
    rc = []
    for br in range(gh // 2):
        for bc in range(gw // 2):
            for ir in range(2):
                for ic in range(2):
                    rc.append((br * 2 + ir, bc * 2 + ic))
    return np.array(rc, np.int64)


def encode(w: W, px: np.ndarray) -> np.ndarray:
    vc = w.h["vision_config"]
    P, D, NH = vc["patch_size"], vc["hidden_size"], vc["num_heads"]
    hd = D // NH
    gh, gw = px.shape[0] // P, px.shape[1] // P
    rc = patch_order(gh, gw)
    # patches [N][3][16][16]; the two temporal kernel slices see the same frame
    pt = px.reshape(gh, P, gw, P, 3).transpose(0, 2, 4, 1, 3)  # [gh][gw][3][16][16]
    pt = pt[rc[:, 0], rc[:, 1]].reshape(len(rc), -1)
    cw = w["patch_embed.proj.weight"]  # [D][3][2][16][16]
    cw = (cw[:, :, 0] + cw[:, :, 1]).reshape(D, -1)
    x = pt @ cw.T + w["patch_embed.proj.bias"]
    # bilinear position embedding, align_corners
    G = int(math.isqrt(vc["num_position_embeddings"]))
    pe = w["pos_embed.weight"]

    def lin(n):
        f = np.linspace(0, G - 1, n, dtype=np.float32)
        lo = f.astype(np.int64)
        return lo, np.minimum(lo + 1, G - 1), f - lo

    hl, hh, dh = lin(gh)
    wl, wh, dw = lin(gw)
    r, c = rc[:, 0], rc[:, 1]
    pos = (
        pe[hl[r] * G + wl[c]] * ((1 - dh[r]) * (1 - dw[c]))[:, None]
        + pe[hl[r] * G + wh[c]] * ((1 - dh[r]) * dw[c])[:, None]
        + pe[hh[r] * G + wl[c]] * (dh[r] * (1 - dw[c]))[:, None]
        + pe[hh[r] * G + wh[c]] * (dh[r] * dw[c])[:, None]
    )
    x = (x + pos).astype(np.float32)
    # 2-D RoPE
    theta = vc.get("rope_theta", 10000.0)
    sd = hd // 2
    inv = 1.0 / theta ** (np.arange(0, sd, 2, dtype=np.float32) / sd)  # [18]
    ang = np.concatenate([r[:, None] * inv, c[:, None] * inv], 1).astype(np.float32)  # [N][36]
    ang = np.concatenate([ang, ang], 1)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rot(t):
        return t * cos + np.concatenate([-t[..., hd // 2 :], t[..., : hd // 2]], -1) * sin

    N = len(rc)
    for L in range(vc["depth"]):
        p = f"blocks.{L}."
        h = layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"])
        qkv = (h @ w[p + "attn.qkv.weight"].T + w[p + "attn.qkv.bias"]).reshape(N, 3, NH, hd)
        q, k, v = rot(qkv[:, 0]), rot(qkv[:, 1]), qkv[:, 2]
        o = np.empty((N, NH, hd), np.float32)
        for hh_ in range(NH):
            s = (q[:, hh_] @ k[:, hh_].T) / math.sqrt(hd)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o[:, hh_] = s @ v[:, hh_]
        x = x + o.reshape(N, D) @ w[p + "attn.proj.weight"].T + w[p + "attn.proj.bias"]
        h = layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"])
        h = gelu_tanh(h @ w[p + "mlp.linear_fc1.weight"].T + w[p + "mlp.linear_fc1.bias"])
        x = (x + h @ w[p + "mlp.linear_fc2.weight"].T + w[p + "mlp.linear_fc2.bias"]).astype(np.float32)
    h = layer_norm(x, w["merger.norm.weight"], w["merger.norm.bias"]).reshape(N // 4, 4 * D)
    h = gelu_erf(h @ w["merger.linear_fc1.weight"].T + w["merger.linear_fc1.bias"])
    return (h @ w["merger.linear_fc2.weight"].T + w["merger.linear_fc2.bias"]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("myllm")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--max-pixels", type=int, default=1024 * 1024)
    ap.add_argument("--pixels")
    ap.add_argument("--grid")
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    if o.pixels:
        gh, gw = map(int, o.grid.split(","))
        px = np.fromfile(o.pixels, np.float32).reshape(gh * 16, gw * 16, 3)
    else:
        px = load_pixels(o.image, o.max_pixels)
    os.makedirs(o.out, exist_ok=True)
    px.astype(np.float32).tofile(os.path.join(o.out, "pixels.bin"))
    e = encode(W(o.myllm), px)
    e.tofile(os.path.join(o.out, "embeds.bin"))
    with open(os.path.join(o.out, "grid.txt"), "w") as f:
        f.write(f"{px.shape[0] // 16} {px.shape[1] // 16}\n")
    print("grid", px.shape[0] // 16, px.shape[1] // 16, "tokens", len(e), "rms", float(np.sqrt((e**2).mean())))


if __name__ == "__main__":
    main()
