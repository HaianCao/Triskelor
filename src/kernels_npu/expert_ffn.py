# expert_ffn.py - MoE expert FFNs of Qwen4 on the NPU, one expert per column.
#
#   y_e = down_e( silu(gate_e x) * up_e x )        x [2048], y_e [2048], inter 512
#
# Column j (4 cores) runs expert j of the call; each core has ONE input stream (w) and ONE
# output stream (o), so a column uses 5 of the mem tile's 6 channels each way:
#   w (shim -> mem tile -> split to the 4 cores, one 1280-word element each):
#       x element (x as bf16, same for every core)
#       gate blocks, then up blocks: core p owns intermediate rows 128p .. +128
#       h element (the full h [512] f32, same for every core; see below)
#       down blocks: element b holds the 4 consecutive blocks 4b .. 4b+3; core p gets block
#       4b + p = (m-tile 2b + p//2, k-block p%2) and accumulates partial sums [32 m-tiles]
#   o (cores -> mem tile join -> shim):
#       h stage: core p writes silu(g) * u for its 128 rows; drained to DDR, then the shim
#       sends the 4 parts back to every core as the h element (the host awaits the drain)
#       y stage: core p's 1024 partial sums; y[m-tile 2b+q] = o_{2q}[b] + o_{2q+1}[b]
#
# Expert blobs are the engine's (experts.bin): gate | up | down, q4nx canonical order.
# Kernels: src/kernels_npu/aie/q4nx_ffn.cc (centred codes, hi+lo group sums).
# Runtime args: w (C expert blobs, uint32), xin (uint32 [1280]: x as 2048 bf16 + pad),
#               o (uint32 [C][O_COL]: h stage [10240] then y stage [4096] per column).

import argparse
import os
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernels._common import _include_dirs, _make_extern
from aie.utils.hostruntime.argparse import add_compile_args, device_from_args
from aie.utils.hostruntime.cli import run_design_cli
from ml_dtypes import bfloat16

HERE = os.path.dirname(os.path.abspath(__file__))
KSRC = os.path.join(HERE, "aie", "q4nx_ffn.cc")
AIE_KERNELS = os.path.join(os.environ.get("MLIR_AIE_DIR", "mlir-aie"), "aie_kernels")

H, I = 2048, 512
ROWS = 4
Q4G = int(os.environ.get("Q4G", "32"))  # experts' group: 32 (5120-byte blocks) or 64 (4608)
BW = (5120 if Q4G == 32 else 4608) // 4  # words per q4nx block (and per w element per core)
MAT_BLOCKS = I * H // (32 * 256)  # 128
EXPERT_WORDS = 3 * MAT_BLOCKS * BW
O_CORE = 2 * H // ROWS  # 1024 words per core per o element
H_STAGE = BW // 128 * O_CORE  # the h refill reads BW / 128 pieces of 128 at stride O_CORE
O_COL = H_STAGE + ROWS * O_CORE
X_WORDS = BW


def u32(n):
    return np.ndarray[(n,), np.dtype[np.uint32]]


def _obj_name(flags):
    """An explicit object name is the whole cache identity in IRON: hash the source and flags into it."""
    import hashlib

    h = hashlib.sha1(open(KSRC, "rb").read() + " ".join(flags).encode()).hexdigest()[:10]
    return f"q4nx_ffn_{h}.o"


def kernels(debug=0):
    xb = np.ndarray[(H,), np.dtype[bfloat16]]
    hb = np.ndarray[(I,), np.dtype[bfloat16]]
    sx = np.ndarray[(H // 32 * 4,), np.dtype[bfloat16]]
    sh = np.ndarray[(I // 32 * 4,), np.dtype[bfloat16]]
    gu = np.ndarray[(I // ROWS,), np.dtype[np.float32]]
    blk, oc = u32(BW), u32(O_CORE)
    flags = ["-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16", f"-DQ4G={Q4G}"] + ([f"-DFFN_DEBUG={debug}"] if debug else [])
    first = _make_extern("ffn_mv_x", KSRC, [blk, xb, gu, sx, np.int32, np.int32], compile_flags=flags,
                         include_dirs=_include_dirs() + [AIE_KERNELS], object_file_name=_obj_name(flags))
    bind = first.object_file.bind
    return dict(
        mv_x=first,
        mv_h=bind("ffn_mv_h", [blk, hb, oc, sh, np.int32, np.int32]),
        load_x=bind("ffn_load_x", [blk, xb, sx]),
        load_h=bind("ffn_load_h", [blk, hb, sh]),
        zero_gu=bind("ffn_zero_gu", [gu]),
        zero_o=bind("ffn_zero_o", [oc]),
        glu=bind("ffn_glu", [gu, gu, oc]),
        types=dict(xb=xb, hb=hb, sx=sx, sh=sh, gu=gu, blk=blk, oc=oc),
    )


@iron.jit
def expert_ffn(w_in: In, x_in: In, o_out: Out, *, cols: CompileTime[int] = 1, debug: CompileTime[int] = 0,
               xper: CompileTime[int] = 0, group: CompileTime[int] = 32):
    """xper = 1: every column has its own x (x_in is cols x X_WORDS), e.g. two tokens of a verify pass."""
    k = kernels(debug)
    t = k["types"]

    def make_core(kb_down):
        def core_fn(w_c, o_p, mv_x, mv_h, load_x, load_h, zero_gu, zero_o, glu, xb, sx, hb, sh, g, u):
            e = w_c.acquire(1)
            load_x(e, xb, sx)
            w_c.release(1)
            zero_gu(g)
            for mt in range_(4):
                for kb in range_(8):
                    w = w_c.acquire(1)
                    mv_x(w, xb, g, sx, kb, mt)
                    w_c.release(1)
            zero_gu(u)
            for mt in range_(4):
                for kb in range_(8):
                    w = w_c.acquire(1)
                    mv_x(w, xb, u, sx, kb, mt)
                    w_c.release(1)
            o = o_p.acquire(1)
            glu(g, u, o)
            o_p.release(1)
            e = w_c.acquire(1)
            load_h(e, hb, sh)
            w_c.release(1)
            o = o_p.acquire(1)
            zero_o(o)
            for b in range_(32):
                w = w_c.acquire(1)
                mv_h(w, hb, o, sh, kb_down, b)
                w_c.release(1)
            o_p.release(1)

        return core_fn

    shim = [Tile(j, 0) for j in range(cols)]
    workers, w_prods, o_conses = [], [], []
    for j in range(cols):
        of_w = ObjectFifo(u32(ROWS * BW), name=f"w{j}")
        w_prods.append(of_w.prod(tile=shim[j]))
        w_cores = of_w.cons().split([BW * i for i in range(ROWS)], obj_types=[t["blk"]] * ROWS,
                                    names=[f"w{j}_{i}" for i in range(ROWS)])
        of_o = ObjectFifo(u32(ROWS * O_CORE), name=f"o{j}")
        o_conses.append(of_o.cons(tile=shim[j]))
        o_cores = of_o.prod().join([O_CORE * i for i in range(ROWS)], obj_types=[t["oc"]] * ROWS,
                                   names=[f"o{j}_{i}" for i in range(ROWS)])
        for p in range(ROWS):
            bufs = [iron.Buffer(type=t[n], name=f"{n}_{j}_{p}") for n in ("xb", "sx", "hb", "sh")]
            g = iron.Buffer(type=t["gu"], name=f"g_{j}_{p}")
            u = iron.Buffer(type=t["gu"], name=f"u_{j}_{p}")
            workers.append(Worker(make_core(p % 2), [w_cores[p].cons(), o_cores[p].prod(), k["mv_x"], k["mv_h"],
                                                     k["load_x"], k["load_h"], k["zero_gu"], k["zero_o"], k["glu"],
                                                     *bufs, g, u]))

    W_ALL = cols * EXPERT_WORDS
    mat = MAT_BLOCKS * BW

    def tap_gu(j, m):  # [b 32][core p 4: quarter p][block 2 x 640]
        return TensorAccessPattern((W_ALL,), j * EXPERT_WORDS + m * mat, [32, ROWS, 2, BW // 2],
                                   [BW, 32 * BW, BW // 2, 1])

    def tap_down(j):  # [b 32][core p 4: block 4b+p][block 2 x 640]
        return TensorAccessPattern((W_ALL,), j * EXPERT_WORDS + 2 * mat, [32, ROWS, 2, BW // 2],
                                   [ROWS * BW, BW, BW // 2, 1])

    X_ALL = cols * X_WORDS if xper else X_WORDS

    def tap_x(j):
        return TensorAccessPattern((X_ALL,), j * X_WORDS if xper else 0, [ROWS, 2, BW // 2], [0, BW // 2, 1])
    O_ALL = cols * O_COL

    def tap_h_drain(j):
        return TensorAccessPattern((O_ALL,), j * O_COL, [ROWS * O_CORE], [1])

    def tap_h_fill(j):  # every core: the 4 parts (128 words at stride O_CORE) + 6 pieces of padding
        return TensorAccessPattern((O_ALL,), j * O_COL, [ROWS, BW // 128, 128], [0, O_CORE, 1])

    def tap_y(j):
        return TensorAccessPattern((O_ALL,), j * O_COL + H_STAGE, [ROWS * O_CORE], [1])

    def sequence(w, x, o, w_hs, o_hs):
        tg = TaskGroup()
        for j in range(cols):
            w_hs[j].fill(x, tap_x(j), group=tg)
            w_hs[j].fill(w, tap_gu(j, 0), group=tg)
            w_hs[j].fill(w, tap_gu(j, 1), group=tg)
            o_hs[j].drain(o, tap_h_drain(j), wait=True, group=tg)
        tg.finish()
        tg = TaskGroup()
        for j in range(cols):
            w_hs[j].fill(o, tap_h_fill(j), group=tg)
            w_hs[j].fill(w, tap_down(j), group=tg)
            o_hs[j].drain(o, tap_y(j), wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [u32(W_ALL), u32(X_ALL), u32(O_ALL), w_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# ---------------------------------------------------------------- host side helpers


def gather_y(o, cols):
    """o (uint32 [cols * O_COL]) -> y float32 [cols, 2048]."""
    o = np.asarray(o).view(np.float32).reshape(cols, O_COL)[:, H_STAGE:].reshape(cols, ROWS, 32, 32)
    y = np.empty((cols, 64, 32), np.float32)
    y[:, 0::2] = o[:, 0] + o[:, 1]
    y[:, 1::2] = o[:, 2] + o[:, 3]
    return y.reshape(cols, H)


def load_experts(myllm, layer, ids):
    import json

    h = json.load(open(os.path.join(myllm, "header.json")))
    x = h["experts"]
    mm = np.memmap(os.path.join(myllm, x["file"]), np.uint8, "r")
    eb = x["expert_bytes"]
    assert eb == EXPERT_WORDS * 4
    base = layer * x["experts"]
    return np.concatenate([np.asarray(mm[(base + e) * eb:(base + e + 1) * eb]) for e in ids]).view(np.uint32)


def reference(w, x, cols):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    import q4nx

    blobs = np.asarray(w).view(np.uint8).reshape(cols, 3, -1)
    xf = np.asarray(x, np.float32).astype(np.float64)
    out = []
    for j in range(cols):
        g = q4nx.dequantize(*q4nx.unpack(blobs[j, 0], I, H)).astype(np.float64) @ xf
        u = q4nx.dequantize(*q4nx.unpack(blobs[j, 1], I, H)).astype(np.float64) @ xf
        hh = g / (1 + np.exp(-g)) * u
        out.append(q4nx.dequantize(*q4nx.unpack(blobs[j, 2], H, I)).astype(np.float64) @ hh)
    return np.stack(out)


def _argparser():
    p = argparse.ArgumentParser(prog="expert_ffn")
    add_compile_args(p, with_elf=True)
    p.add_argument("--cols", type=int, default=1)
    p.add_argument("--myllm", default="models/triskelor/qwen4-35b-a3b")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--bench", type=int, default=0, help="timed iterations after the check")
    p.add_argument("--x", default="", help=".npy with a real expert input (float32 [2048])")
    p.add_argument("--xper", type=int, default=0, help="1: one x per column")
    return p


def _kwargs(o):
    return dict(cols=o.cols, debug=int(os.environ.get("FFN_DEBUG", "0")), xper=o.xper, group=Q4G)


def _run_and_verify(o):
    rng = np.random.default_rng(0)
    w = load_experts(o.myllm, o.layer, list(range(o.cols)))
    xf = np.load(o.x).astype(np.float32) if o.x else (rng.standard_normal(H) * 0.5).astype(np.float32)
    xb = xf.astype(bfloat16)
    nx = o.cols if o.xper else 1
    xs = [(xf * (1 + 0.5 * j) * (-1) ** j).astype(bfloat16) for j in range(nx)]  # different per column
    xin = np.zeros(nx * X_WORDS, np.uint32)
    for j in range(nx):
        xin[j * X_WORDS: j * X_WORDS + H // 2] = xs[j].view(np.uint32)
    w_t = iron.tensor(w, device="npu")
    x_t = iron.tensor(xin, device="npu")
    o_t = iron.zeros((o.cols * O_COL,), dtype=np.uint32, device="npu")
    expert_ffn(w_t, x_t, o_t, **_kwargs(o))
    got = gather_y(o_t.numpy(), o.cols).astype(np.float64)
    ref = reference(w, xb, o.cols) if not o.xper else np.concatenate(
        [reference(w.reshape(o.cols, -1)[j], xs[j], 1) for j in range(o.cols)])
    err = np.sqrt(((got - ref) ** 2).sum() / (ref ** 2).sum())
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    import q4nx
    blobs = w.view(np.uint8).reshape(o.cols, 3, -1)
    xd = np.asarray(xb, np.float32).astype(np.float64)
    g = q4nx.dequantize(*q4nx.unpack(blobs[0, 0], I, H)).astype(np.float64) @ xd
    u = q4nx.dequantize(*q4nx.unpack(blobs[0, 1], I, H)).astype(np.float64) @ xd
    href = g / (1 + np.exp(-g)) * u
    hn = o_t.numpy().view(np.float32)[:H_STAGE].reshape(BW // 128, O_CORE)[:ROWS, :128].reshape(-1).astype(np.float64)
    rel = lambda a, b: np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())
    if os.environ.get("FFN_DEBUG", "0") != "0":
        want = {"1": g, "2": u, "3": g * u, "4": np.exp(-g), "5": 1 / (1 + np.exp(-g))}[os.environ["FFN_DEBUG"]]
        print(f"debug {os.environ['FFN_DEBUG']}: rel err {rel(hn, want):.4g}  vs g {rel(hn, g):.4g} vs u {rel(hn, u):.4g}")
        print("  npu", hn[:6])
        print("  g  ", g[:6])
        print("  u  ", u[:6])
        return
    print(f"h: rel err {rel(hn, href):.4g}; h vs silu-exact-of-NPU? first values npu {hn[:4]} ref {href[:4]}")
    hd = np.asarray(hn.astype(np.float32).astype(bfloat16), np.float32).astype(np.float64)
    yd = q4nx.dequantize(*q4nx.unpack(blobs[0, 2], H, I)).astype(np.float64) @ hd
    print(f"y from NPU h (exact down): rel err vs got {rel(got[0], yd):.4g}, vs ref {rel(yd, ref[0]):.4g}")
    print(f"rel rms err {err:.4g}  (rms ref {np.sqrt((ref ** 2).mean()):.4g})", "PASS!" if err < 0.02 else "FAIL")
    if o.bench:
        from aie.utils.benchmark import print_benchmark, run_iters

        r = run_iters(expert_ffn, w_t, x_t, o_t, warmup=3, iters=o.bench, **_kwargs(o))
        print_benchmark(r)
        t = (r.npu or r.dispatch or r.e2e).median_us
        print(f"{o.cols} experts: {t:.1f} us, weights {w.nbytes / t / 1e3:.1f} GB/s")


def main():
    o = _argparser().parse_args()
    run_design_cli(expert_ffn, o, compile_kwargs=_kwargs, run_and_verify=_run_and_verify,
                   device=lambda x: device_from_args(x, n_cols=None), validate=lambda o: None)


if __name__ == "__main__":
    main()
