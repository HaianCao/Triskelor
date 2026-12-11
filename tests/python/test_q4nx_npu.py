r"""Check tools/q4nx.py against mlir-aie (bit layout) and on the NPU (qgemv, rows=1).

Run inside the IRON env:  scripts\iron_py.cmd tests\tools\test_q4nx_npu.py [--npu]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src", "kernels_npu"))
import q4nx  # noqa: E402
from aie.iron.kernels.quant import q4nx_unpack  # noqa: E402

rng = np.random.default_rng(0)
N, K = 512, 2048
w = (rng.standard_normal((N, K)) * 0.02).astype(np.float32)
w[3, :32] += 0.5  # an outlier group
codes, sc, mn = q4nx.quantize(w)
blocks = q4nx.pack(codes, sc, mn)  # [nb, kb, 5120]

# 1. our unpack round-trips
c2, s2, m2 = q4nx.unpack(blocks.reshape(-1), N, K)
assert (c2 == codes).all() and (s2 == sc).all() and (m2 == mn).all(), "pack/unpack round trip"

# 2. mlir-aie's q4nx_unpack reads the same weights: codes [k, n] per block
ac, asc, amn = q4nx_unpack(blocks.reshape(-1, q4nx.BLOCK_BYTES))
nb, kb = N // 32, K // 256
ac = ac.reshape(nb, kb, 256, 32).transpose(0, 3, 1, 2).reshape(N, K)
asc = asc.reshape(nb, kb, 8, 32).transpose(0, 3, 1, 2).reshape(N, K // 32)
amn = amn.reshape(nb, kb, 8, 32).transpose(0, 3, 1, 2).reshape(N, K // 32)
assert (ac == codes).all(), "codes vs mlir-aie"
assert (asc == q4nx.bf16_bits_to_f32(sc)).all() and (amn == q4nx.bf16_bits_to_f32(mn)).all(), "params vs mlir-aie"
print("layout matches mlir-aie q4nx_unpack")

deq = q4nx.dequantize(codes, sc, mn)
err = np.sqrt(np.mean((deq - w) ** 2)) / np.sqrt(np.mean(w**2))
print(f"quantization rel RMS error {err:.4f}  (min codes {codes.min()}, max {codes.max()})")
assert codes.min() >= 0 and (deq.reshape(N, -1, 32).min(-1) <= w.reshape(N, -1, 32).min(-1) + 1e-6).all()

if "--npu" in sys.argv:
    import aie.iron as iron
    from ml_dtypes import bfloat16
    from qgemv import qgemv

    x = rng.standard_normal(K).astype(np.float32)
    xx = np.concatenate([x, np.ones(K)]).astype(bfloat16)
    w_t = iron.tensor(blocks.reshape(-1).view(np.uint32), device="npu")
    x_t = iron.tensor(xx, device="npu")
    y_t = iron.zeros((N,), dtype=np.float32, device="npu")
    qgemv(w_t, x_t, y_t, dim=K, out=N, cols=8, rows=1)
    xn = xx[:K].astype(np.float64)
    xn = xn / np.sqrt(np.mean(xn**2) + 1e-6)
    ref_q = deq.astype(np.float64) @ xn
    ref_f = w.astype(np.float64) @ xn
    got = y_t.numpy().astype(np.float64)
    e_q = np.abs(got - ref_q).max() / np.abs(ref_q).max()
    e_f = np.sqrt(np.mean((got - ref_f) ** 2)) / np.sqrt(np.mean(ref_f**2))
    print(f"NPU vs dequantized ref: max rel err {e_q:.4f};  vs original fp32 W: rel RMS {e_f:.4f}")
    print("PASS" if e_q < 0.025 else "FAIL")
