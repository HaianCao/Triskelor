"""Perplexity of the numpy reference model (bf16 checkpoint or a .myllm export) on token-id files.

  python ppl_ref.py <checkpoint dir | .myllm dir> --ids a.ids b.ids --out DIR [--chunk 256] [--every 8]

For each ids file (comma-separated token ids) writes DIR/<name>.nll.npy (float64 [N-1], -log p(ids[t+1])),
DIR/<name>.top1.npy (int32 [N-1], argmax of logits[t]) and DIR/<name>.lp.npy (float32 [P, V], log-softmax at
t = 0, every, 2*every, ... for KL comparisons), and prints the perplexity. Compare with
triskelor --ppl (same file layout) using ppl_compare.py.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_model import load  # noqa: E402


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--every", type=int, default=8)
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    model = load(o.model)
    for path in o.ids:
        name = os.path.splitext(os.path.basename(path))[0]
        ids = [int(s) for s in open(path).read().split(",") if s.strip()]
        N = len(ids)
        st = model.new_state()
        nll = np.zeros(N - 1)
        top1 = np.zeros(N - 1, np.int32)
        lps = []
        t_start = time.time()
        for c0 in range(0, N, o.chunk):
            chunk = ids[c0 : c0 + o.chunk]
            logits = model.forward(chunk, st)
            lp = log_softmax(logits)
            for j in range(len(chunk)):
                t = c0 + j
                if t >= N - 1:
                    break
                nll[t] = -lp[j, ids[t + 1]]
                top1[t] = int(np.argmax(lp[j]))
                if t % o.every == 0:
                    lps.append(lp[j].astype(np.float32))
            done = min(c0 + o.chunk, N)
            print(f"[{time.time() - t_start:7.1f}s] {name}: {done}/{N} tokens, ppl so far "
                  f"{np.exp(nll[: done - 1].mean()):.4f}", flush=True)
        np.save(os.path.join(o.out, f"{name}.nll.npy"), nll)
        np.save(os.path.join(o.out, f"{name}.top1.npy"), top1)
        np.save(os.path.join(o.out, f"{name}.lp.npy"), np.stack(lps))
        print(f"{name}: N={N} ppl {np.exp(nll.mean()):.4f}  ({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
