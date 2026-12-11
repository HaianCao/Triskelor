"""Compare two golden dumps file by file (ref_model.py --out vs triskelor --dump).

  python compare_golden.py <reference dir> <candidate dir> [--strict 1e-4] [--min-cos 0.999]

Prints max relative error and cosine similarity per tensor; exit code 1 if any tensor fails.
--strict sets a max-relative-error bound (exact mode); otherwise only cosine is checked.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--strict", type=float, default=None)
    ap.add_argument("--min-cos", type=float, default=0.999)
    o = ap.parse_args()
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(o.cand, "s*.bin")))
    bad, worst_rel, worst_cos, n = [], 0.0, 1.0, 0
    for fn in files:
        rp = os.path.join(o.ref, fn)
        if not os.path.exists(rp) or "experts" in fn:
            continue
        a = np.fromfile(os.path.join(o.cand, fn), "<f4").astype(np.float64)
        b = np.fromfile(rp, "<f4").astype(np.float64)
        if a.shape != b.shape:
            bad.append(f"{fn}: size {a.size} vs {b.size}")
            continue
        rel = float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))
        cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))
        n += 1
        worst_rel, worst_cos = max(worst_rel, rel), min(worst_cos, cos)
        fail = (o.strict is not None and rel > o.strict) or cos < o.min_cos
        if fail or fn.endswith(("logits.bin", "final.bin")) or "layer_out" in fn:
            print(f"{fn:32s} max rel {rel:.2e}  cos {cos:.7f}{'  FAIL' if fail else ''}")
        if fail:
            bad.append(fn)
    print(f"{n} tensors compared: worst max rel {worst_rel:.2e}, worst cos {worst_cos:.7f}")
    if n == 0:
        print("nothing compared")
        sys.exit(1)
    print("ALL OK" if not bad else f"FAILED: {bad[:5]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
