"""Compare the engine's vision dumps (tests/vision_test: pixels [T][H][W][3] frames, embeds) with
vision_hf_check.py output (pixel_values in patch layout, embeds).

  python vision_cmp.py <engine dir> <hf dir>
"""

import sys

import numpy as np


def patchify(px: np.ndarray, gt: int, gh: int, gw: int) -> np.ndarray:
    """frames [F][H][W][3] (F = 2 gt; an image: 1 frame, repeated) -> [gt*gh*gw][3*2*16*16] like
    Qwen3VLVideoProcessor.patchify / Qwen2VLImageProcessor."""
    P, M = 16, 2
    if px.shape[0] == 1:
        px = np.repeat(px, 2, 0)
    v = px.transpose(0, 3, 1, 2).reshape(gt, 2, 3, gh // M, M, P, gw // M, M, P)
    v = v.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return v.reshape(gt * gh * gw, 3 * 2 * P * P)


def unpatchify(pv: np.ndarray, gt: int, gh: int, gw: int) -> np.ndarray:
    """inverse of patchify: [gt*gh*gw][3*2*16*16] -> frames [2 gt][H][W][3]"""
    P, M = 16, 2
    v = pv.reshape(gt, gh // M, gw // M, M, M, 3, 2, P, P)  # t, bh, bw, ih, iw, c, tp, py, px
    v = v.transpose(0, 6, 1, 3, 7, 2, 4, 8, 5)  # t, tp, bh, ih, py, bw, iw, px, c
    return np.ascontiguousarray(v.reshape(gt * 2, gh * P, gw * P, 3))


def main():
    if sys.argv[1] == "--unpatch":  # vision_cmp.py --unpatch <hf dir> <out file>
        gt, gh, gw = map(int, open(sys.argv[2] + "/grid.txt").read().split())
        pv = np.fromfile(sys.argv[2] + "/pixels.bin", np.float32)
        unpatchify(pv, gt, gh, gw).tofile(sys.argv[3])
        print(f"{gh},{gw},{2 * gt}")
        return
    e_dir, h_dir = sys.argv[1], sys.argv[2]
    gt, gh, gw = map(int, open(h_dir + "/grid.txt").read().split())
    eg = list(map(int, open(e_dir + "/grid.txt").read().split()))
    print("grid hf", (gt, gh, gw), "engine", eg)
    hp = np.fromfile(h_dir + "/pixels.bin", np.float32).reshape(gt * gh * gw, -1)
    ep = np.fromfile(e_dir + "/pixels.bin", np.float32)
    nf = ep.size // (gh * 16 * gw * 16 * 3)
    ep = patchify(ep.reshape(nf, gh * 16, gw * 16, 3), gt, gh, gw)
    d = np.abs(ep - hp) * 127.5
    print("pixels: max diff %.2f /255, mean %.4f, share > 0.5: %.5f" % (d.max(), d.mean(), (d > 0.5).mean()))
    he = np.fromfile(h_dir + "/embeds.bin", np.float32).reshape(-1, 2048)
    ee = np.fromfile(e_dir + "/embeds.bin", np.float32).reshape(-1, 2048)
    rel = np.linalg.norm(ee - he) / np.linalg.norm(he)
    cos = (ee * he).sum(1) / np.linalg.norm(ee, axis=1) / np.linalg.norm(he, axis=1)
    print("embeds: rel err %.4f, row cos min %.5f mean %.5f" % (rel, cos.min(), cos.mean()))


if __name__ == "__main__":
    main()
