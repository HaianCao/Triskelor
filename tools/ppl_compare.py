"""Compare perplexity runs (ppl_ref.py / triskelor --ppl outputs) against a baseline directory.

  python ppl_compare.py <baseline dir> <dir> [<dir> ...] [--names en vi code]

Per text: perplexity, relative change vs the baseline, top-1 agreement with the baseline's argmax,
and the mean KL(baseline || run) over the sampled positions (.lp.npy).
"""
import argparse
import glob
import os

import numpy as np


def load(d, name):
    nll = np.load(os.path.join(d, f"{name}.nll.npy"))
    top1 = np.load(os.path.join(d, f"{name}.top1.npy"))
    lp = np.load(os.path.join(d, f"{name}.lp.npy"), mmap_mode="r")
    return nll, top1, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", nargs="*")
    o = ap.parse_args()
    names = o.names or sorted(os.path.basename(p)[: -len(".nll.npy")] for p in glob.glob(os.path.join(o.base, "*.nll.npy")))
    print(f"{'text':6} {'run':28} {'ppl':>9} {'dppl':>8} {'top1=base':>9} {'KL(base||run)':>13}")
    tot = {}
    for name in names:
        bn, bt, bl = load(o.base, name)
        print(f"{name:6} {os.path.basename(o.base.rstrip('/')):28} {np.exp(bn.mean()):9.4f}")
        for r in o.runs:
            if not os.path.exists(os.path.join(r, f"{name}.nll.npy")):
                continue
            rn, rt, rl = load(r, name)
            n = min(len(bn), len(rn))
            ppl_b, ppl_r = np.exp(bn[:n].mean()), np.exp(rn[:n].mean())
            agree = float((bt[:n] == rt[:n]).mean())
            m = min(len(bl), len(rl))
            kl = float(np.mean([(np.exp(bl[i].astype(np.float64)) * (bl[i].astype(np.float64) - rl[i])).sum() for i in range(m)]))
            print(f"{'':6} {os.path.basename(r.rstrip('/')):28} {ppl_r:9.4f} {100 * (ppl_r / ppl_b - 1):+7.2f}% "
                  f"{100 * agree:8.1f}% {kl:13.5f}")
            t = tot.setdefault(r, [0.0, 0.0, 0])
            t[0] += bn[:n].sum(); t[1] += rn[:n].sum(); t[2] += n
    for r, (sb, sr, n) in tot.items():
        print(f"all    {os.path.basename(r.rstrip('/')):28} ppl {np.exp(sr / n):.4f} vs base {np.exp(sb / n):.4f}: "
              f"{100 * (np.exp((sr - sb) / n) - 1):+.2f}%  ({n} tokens)")


if __name__ == "__main__":
    main()
