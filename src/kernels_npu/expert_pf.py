# expert_pf.py - MoE experts of Qwen4 in prefill on the NPU. One expert per column,
# TM tokens per call (a GEMM instead of expert_ffn.py's GEMV):
#
#   Y_e = down_e( silu(X_e gate_e^T) * (X_e up_e^T) )     X_e [TM][2048], inter 512
#
# Column j (4 cores), core p, two input streams and one output stream:
#   w (shim -> mem tile -> split, one q4nx block of 1280 words per core per element):
#       gate blocks, up blocks: core p owns intermediate rows 128p .. +128 (n-blocks 4p .. 4p+3),
#       its 32 blocks of a matrix are contiguous: (m-tile mt, k-block kb) = 32p + 8mt + kb
#       down blocks: core p owns outputs 512p .. +512 (n-blocks 16p ..), blocks 32p + 2i + kb
#   x (shim -> broadcast to the 4 cores, elements of one k-block of x: TM x 256 bf16, A layout):
#       gate and up: x's 8 k-blocks, once per m-tile (4 x 2 passes)
#       down: h's 2 k-blocks (from the h stage in DDR, drained first)
#   o (cores -> join -> shim, TM x 64 words per core per element):
#       h stage: core p's h columns 128p .. +128 as down's x, drained into the 2 x k-blocks
#       y stage: 8 elements per core: rows of 64 outputs (n-blocks 2e, 2e+1 of the core)
# Kernels: src/kernels_npu/aie/q4nx_pf.cc.
# Runtime args: w (C expert blobs, uint32), xin (uint32 [C][16][TM*64]: tiled bf16 x),
#               o (uint32 [C][O_COL]: h stage [4 * TM*64] then y [TM][2048] f32).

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
KSRC = os.path.join(HERE, "aie", "q4nx_pf.cc")
AIE_KERNELS = os.path.join(os.environ.get("MLIR_AIE_DIR", "mlir-aie"), "aie_kernels")

H, I = 2048, 512
ROWS = 4
BW = 5120 // 4  # words per q4nx block
MAT_BLOCKS = I * H // (32 * 256)  # 128
EXPERT_WORDS = 3 * MAT_BLOCKS * BW


def u32(n):
    return np.ndarray[(n,), np.dtype[np.uint32]]


def geom(tm):
    xw = tm * 64  # words of one x element (tm x 128 bf16: half a k-block)
    oc = tm * 64  # words per core per o element
    h_stage = 4 * xw  # h as down's 4 x elements (core p: k 128p .. +128)
    o_col = h_stage + tm * H
    return xw, oc, h_stage, o_col


def _obj_name(flags):
    import hashlib

    h = hashlib.sha1(open(KSRC, "rb").read() + " ".join(flags).encode()).hexdigest()[:10]
    return f"q4nx_pf_{h}.o"


def kernels(tm, debug=0):
    xw, oc, _, _ = geom(tm)
    blk, xe, oe = u32(BW), u32(xw), u32(oc)
    c = np.ndarray[(tm * 32,), np.dtype[np.float32]]
    wt = np.ndarray[(64 * 72,), np.dtype[np.uint8]]  # 64 bfp16ebs8 tiles of 8 x 8
    hg = np.ndarray[(4 * tm * 32,), np.dtype[bfloat16]]
    flags = [f"-DPF_TM={tm}"] + (["-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"] if os.environ.get("PF_BFP") else []) + ([f"-DPF_DEBUG={debug}"] if debug else [])
    first = _make_extern("pf_mm", KSRC, [blk, xe, c, wt, np.int32], compile_flags=flags,
                         include_dirs=_include_dirs() + [AIE_KERNELS], object_file_name=_obj_name(flags))
    bind = first.object_file.bind
    return dict(
        mm=first,
        zero=bind("pf_zero", [c]),
        gate=bind("pf_gate", [c, hg, np.int32]),
        up=bind("pf_up", [c, hg, oe, np.int32]),
        down=bind("pf_down", [c, oe, np.int32]),
        types=dict(c=c, wt=wt, hg=hg, blk=blk, xe=xe, oe=oe),
    )


@iron.jit
def expert_pf(w_in: In, x_in: In, o_out: Out, *, cols: CompileTime[int] = 1, tm: CompileTime[int] = 16,
              debug: CompileTime[int] = 0):
    k = kernels(tm, debug)
    t = k["types"]
    xw, oc, h_stage, o_col = geom(tm)

    def core_fn(w_c, x_c, o_p, mm, zero, gate, up, down, c, wt, hg):
        def block(c):  # one q4nx block from w, two x elements (its k halves)
            w = w_c.acquire(1)
            for hf in range_(2):
                x = x_c.acquire(1)
                mm(w, x, c, wt, hf)
                x_c.release(1)
            w_c.release(1)

        for mt in range_(4):  # gate
            zero(c)
            for kb in range_(8):
                block(c)
            gate(c, hg, mt)
        o = o_p.acquire(1)
        for mt in range_(4):  # up -> h
            zero(c)
            for kb in range_(8):
                block(c)
            up(c, hg, o, mt)
        o_p.release(1)
        for i in range_(8):  # down: 2 n-blocks per o element
            o = o_p.acquire(1)
            for half in range_(2):
                zero(c)
                for kb in range_(2):
                    block(c)
                down(c, o, half)
            o_p.release(1)

    shim = [Tile(j, 0) for j in range(cols)]
    workers, w_prods, x_prods, o_conses = [], [], [], []
    for j in range(cols):
        of_w = ObjectFifo(u32(ROWS * BW), name=f"w{j}", depth=int(os.environ.get("PF_WDEPTH", "2")))
        w_prods.append(of_w.prod(tile=shim[j]))
        w_cores = of_w.cons().split([BW * i for i in range(ROWS)], obj_types=[t["blk"]] * ROWS,
                                    names=[f"w{j}_{i}" for i in range(ROWS)])
        of_x = ObjectFifo(t["xe"], name=f"x{j}", depth=2)
        x_prods.append(of_x.prod(tile=shim[j]))
        of_o = ObjectFifo(u32(ROWS * oc), name=f"o{j}", depth=1)
        o_conses.append(of_o.cons(tile=shim[j]))
        o_cores = of_o.prod().join([oc * i for i in range(ROWS)], obj_types=[t["oe"]] * ROWS,
                                   names=[f"o{j}_{i}" for i in range(ROWS)])
        for p in range(ROWS):
            c = iron.Buffer(type=t["c"], name=f"c_{j}_{p}")
            wt = iron.Buffer(type=t["wt"], name=f"wt_{j}_{p}")
            hg = iron.Buffer(type=t["hg"], name=f"hg_{j}_{p}")
            workers.append(Worker(core_fn, [w_cores[p].cons(), of_x.cons(), o_cores[p].prod(), k["mm"], k["zero"],
                                            k["gate"], k["up"], k["down"], c, wt, hg]))

    W_ALL = cols * EXPERT_WORDS
    X_ALL = cols * 16 * xw
    O_ALL = cols * o_col
    mat = MAT_BLOCKS * BW

    def tap_w(j, m):  # core p: blocks 32p .. 32p+31 of matrix m, in order
        return TensorAccessPattern((W_ALL,), j * EXPERT_WORDS + m * mat, [32, ROWS, 2, BW // 2],
                                   [BW, 32 * BW, BW // 2, 1])

    def tap_x(j):  # x's 16 elements, 8 times (2 passes x 4 m-tiles)
        return TensorAccessPattern((X_ALL,), j * 16 * xw, [8, 16 * xw // 1024, 1024], [0, 1024, 1])

    def tap_h_drain(j):  # core p's element is h's x element p
        return TensorAccessPattern((O_ALL,), j * o_col, [4 * xw // 1024, 1024], [1024, 1])

    def tap_h_fill(j):  # h's 4 elements once per down n-block (16 per core)
        return TensorAccessPattern((O_ALL,), j * o_col, [16, 4 * xw // 1024, 1024], [0, 1024, 1])

    def tap_y(j):  # stream [e 8][p 4][tok tm][64] -> y[tok][512p + 64e + c]
        return TensorAccessPattern((O_ALL,), j * o_col + h_stage, [8, ROWS, tm, 64], [64, 512, H, 1])

    def sequence(w, x, o, w_hs, x_hs, o_hs):
        tg = TaskGroup()
        for j in range(cols):
            x_hs[j].fill(x, tap_x(j), group=tg)
            w_hs[j].fill(w, tap_w(j, 0), group=tg)
            w_hs[j].fill(w, tap_w(j, 1), group=tg)
            o_hs[j].drain(o, tap_h_drain(j), wait=True, group=tg)
        tg.finish()
        tg = TaskGroup()
        for j in range(cols):
            x_hs[j].fill(o, tap_h_fill(j), group=tg)
            w_hs[j].fill(w, tap_w(j, 2), group=tg)
            o_hs[j].drain(o, tap_y(j), wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [u32(W_ALL), u32(X_ALL), u32(O_ALL), w_prods, x_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# ---------------------------------------------------------------- host side helpers


def tile_x(x, tm):
    """x float [n <= tm][2048] -> uint32 [16][tm*64]: per 128-k slice [mi][kt 16][8][8] bf16."""
    xp = np.zeros((tm, H), np.float32)
    xp[: len(x)] = x
    t = xp.astype(bfloat16).reshape(tm // 8, 8, 16, 16, 8)  # mi, r, slice, kt, s
    t = t.transpose(2, 0, 3, 1, 4)  # slice, mi, kt, r, s
    return np.ascontiguousarray(t).reshape(16, -1).view(np.uint32)


def gather_y(o, cols, tm):
    _, _, h_stage, o_col = geom(tm)
    return np.asarray(o).view(np.float32).reshape(cols, o_col)[:, h_stage:].reshape(cols, tm, H)


def load_experts(myllm, layer, ids):
    import json

    h = json.load(open(os.path.join(myllm, "header.json")))
    x = h["experts"]
    mm = np.memmap(os.path.join(myllm, x["file"]), np.uint8, "r")
    eb = x["expert_bytes"]
    base = layer * x["experts"]
    return np.concatenate([np.asarray(mm[(base + e) * eb:(base + e + 1) * eb]) for e in ids]).view(np.uint32)


def reference(blob, x):
    """blob uint8 (one expert), x float64 [n][2048] -> [n][2048] (exact dequantization)."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    import q4nx

    b = np.asarray(blob).view(np.uint8).reshape(3, -1)
    g = x @ q4nx.dequantize(*q4nx.unpack(b[0], I, H)).astype(np.float64).T
    u = x @ q4nx.dequantize(*q4nx.unpack(b[1], I, H)).astype(np.float64).T
    hh = g / (1 + np.exp(-g)) * u
    return hh @ q4nx.dequantize(*q4nx.unpack(b[2], H, I)).astype(np.float64).T


def _argparser():
    p = argparse.ArgumentParser(prog="expert_pf")
    add_compile_args(p, with_elf=True)
    p.add_argument("--cols", type=int, default=1)
    p.add_argument("--tm", type=int, default=16)
    p.add_argument("--myllm", default="models/triskelor/qwen4-35b-a3b")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--bench", type=int, default=0)
    return p


def _kwargs(o):
    return dict(cols=o.cols, tm=o.tm, debug=int(os.environ.get("PF_DEBUG", "0")))


def _run_and_verify(o):
    rng = np.random.default_rng(0)
    w = load_experts(o.myllm, o.layer, list(range(o.cols)))
    xs = [(rng.standard_normal((o.tm, H)) * 0.5 * (1 + j)).astype(np.float32) for j in range(o.cols)]
    xin = np.concatenate([tile_x(x, o.tm).reshape(-1) for x in xs])
    _, _, _, o_col = geom(o.tm)
    w_t = iron.tensor(w, device="npu")
    x_t = iron.tensor(xin, device="npu")
    o_t = iron.zeros((o.cols * o_col,), dtype=np.uint32, device="npu")
    expert_pf(w_t, x_t, o_t, **_kwargs(o))
    got = gather_y(o_t.numpy(), o.cols, o.tm).astype(np.float64)
    worst = 0
    for j in range(o.cols):
        xb = np.asarray(xs[j].astype(bfloat16), np.float64)
        ref = reference(w.reshape(o.cols, -1)[j], xb)
        err = np.sqrt(((got[j] - ref) ** 2).sum() / (ref ** 2).sum())
        worst = max(worst, err)
        print(f"col {j}: rel rms err {err:.4g}")
    print("PASS!" if worst < 0.02 else "FAIL", f"worst {worst:.4g}")
    if o.bench:
        from aie.utils.benchmark import print_benchmark, run_iters

        r = run_iters(expert_pf, w_t, x_t, o_t, warmup=3, iters=o.bench, **_kwargs(o))
        print_benchmark(r)
        t = (r.npu or r.dispatch or r.e2e).median_us
        flop = 2 * 3 * I * H * o.tm * o.cols
        print(f"{o.cols} experts x {o.tm} tokens: {t:.1f} us, {flop / t / 1e6:.2f} TFLOP/s, weights {w.nbytes / t / 1e3:.1f} GB/s")


def main():
    o = _argparser().parse_args()
    run_design_cli(expert_pf, o, compile_kwargs=_kwargs, run_and_verify=_run_and_verify,
                   device=lambda x: device_from_args(x, n_cols=None), validate=lambda o: None)


if __name__ == "__main__":
    main()
