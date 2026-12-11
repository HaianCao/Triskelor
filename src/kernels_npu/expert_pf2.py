# expert_pf2.py - MoE experts of Qwen4 in prefill on the NPU, second version: one expert per
# column, TM = 64 tokens per call, kernels of the dense GEMM (aie/q4nx_gp.cc, GP_TT = 64):
#
#   Y_e = down_e( silu(X_e gate_e^T) * (X_e up_e^T) )     X_e [64][2048], inter 512
#
# Against expert_pf.py: every q4nx block is dequantized once per 64 tokens (not 16 / 32), x
# arrives as bfp16 from the host (no conversion in the cores, 44% less DMA), h is encoded to
# bfp16 by the cores.
#
# Column j (4 cores), core p; streams w, x in and one out stream (shared by h and y: the mem
# tile has 6 + 6 channels, w split and one join take 5 + 5):
#   phase A (gate, up): core p owns intermediate row blocks 4p + r (r < 4):
#       for r: g = x gate[4p+r]^T (8 k-blocks), u = x up[4p+r]^T, h tiles = bfp16(silu(g) u)
#       w: per (r, matrix) one fill [kb 8][p 4][block]; x: x's 32 elements, 8 times
#       out: one element per core, h as down's x: [sub 4][slot 1024 words] (576 used)
#   phase B (down): core p owns outputs 512p .. +512 = row blocks 16p + rb, k = 512 (2 blocks)
#       for q < 4: for qr < 4: c = h down[16p + 4q + qr]^T -> out element [64 tok][128] bf16
#       w: one fill (blocks of a core contiguous); x: h's 8 elements, 16 times
# Runtime args: w (C expert blobs, uint32; patched per call), x (uint32 [C][X_COL]: bfp16
# elements [kb 8][sub 4][1152]), o (uint32 [C][O_COL]: h stage [kb 2][pp 2][sub 4][1024] then y [64][2048] bf16).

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
from aie.helpers.npdtypes import np_ndarray_type_of

HERE = os.path.dirname(os.path.abspath(__file__))
KSRC = os.path.join(HERE, "aie", "q4nx_gp.cc")
AIE_KERNELS = os.path.join(os.environ.get("MLIR_AIE_DIR", "mlir-aie"), "aie_kernels")

H, I = 2048, 512
TM = 64
ROWS = 4
Q4G = int(os.environ.get("Q4G", "32"))  # experts' group: 32 (5120-byte blocks) or 64 (4608)
BW = (5120 if Q4G == 32 else 4608) // 4  # words per q4nx block
MAT_BLOCKS = I * H // (32 * 256)  # 128
EXPERT_WORDS = 3 * MAT_BLOCKS * BW
XW = 16 * 256 * 9 // 8 // 4  # words per x element (16 tokens x 256 k, bfp16ebs8)
X_COL = 8 * 4 * XW  # 36864
XREP = 8  # mem tile repeats of the x object
OE = 4096  # words per core per out element
H_STAGE = 16 * 1024  # h in DDR: [kb 2][pp 2][sub 4][1024] (576 used of 1024)


def o_col(y16):
    return H_STAGE + TM * H // (2 if y16 else 1)


def u32(n):
    return np.ndarray[(n,), np.dtype[np.uint32]]


def _obj_name(flags):
    import hashlib

    h = hashlib.sha1(open(KSRC, "rb").read() + " ".join(flags).encode()).hexdigest()[:10]
    return f"q4nx_gp_{h}.o"


def kernels(debug=0):
    blk, xe, oe = u32(BW), u32(XW), u32(OE)
    c = np.ndarray[(TM * 32,), np.dtype[np.float32]]
    wt = np.ndarray[(128 * 72,), np.dtype[np.uint8]]
    flags = [f"-DGP_TT={TM}", f"-DQ4G={Q4G}"] + ([f"-DGP_DEBUG={debug}"] if debug else [])
    first = _make_extern("gp_mm", KSRC, [xe, wt, c, np.int32], compile_flags=flags,
                         include_dirs=_include_dirs() + [AIE_KERNELS], object_file_name=_obj_name(flags))
    bind = first.object_file.bind
    return dict(mm=first, zero=bind("gp_zero", [c]), dq=bind("gp_dq", [blk, wt]),
                h=bind("gp_h", [c, c, oe, np.int32]), y16=bind("gp_y16", [c, oe, np.int32]),
                y32=bind("gp_ycopy", [c, oe, np.int32]),
                types=dict(c=c, wt=wt, blk=blk, xe=xe, oe=oe))


@iron.jit
def expert_pf2(w_in: In, x_in: In, o_out: Out, *, cols: CompileTime[int] = 1, y16: CompileTime[int] = 1,
               debug: CompileTime[int] = 0, group: CompileTime[int] = 32):
    k = kernels(debug)
    t = k["types"]

    def core_fn(w_c, x_c, o_p, mm, zero, dq, hq, ycopy, wt, cg, cu):
        def gemm(c, nkb):  # c = x * (the next nkb blocks)^T, x streamed once
            zero(c)
            for _ in range_(nkb):
                w = w_c.acquire(1)
                dq(w, wt)
                w_c.release(1)
                for s in range_(TM // 16):
                    x = x_c.acquire(1)
                    mm(x, wt, c, s)
                    x_c.release(1)

        def xs(c, use):  # one k-block's 4 x elements: c += x * wt^T, or skipped
            for s in range_(TM // 16):
                x = x_c.acquire(1)
                if use:
                    mm(x, wt, c, s)
                x_c.release(1)

        o = o_p.acquire(1)
        for r in range_(4):
            gemm(cg, 8)
            gemm(cu, 8)
            hq(cg, cu, o, r)
        o_p.release(1)
        # down: h arrives 32 times (kb 0 then kb 1 each time); block (rb, kb) uses pass 2 rb + kb;
        # out element: 4 row blocks in bf16 ([64 tok][128]) or 2 in f32 ([64 tok][64])
        per = 4 if y16 else 2
        for q in range_(16 // per):
            o = o_p.acquire(1)
            for qr in range_(per):
                zero(cg)
                for kb in range(2):
                    w = w_c.acquire(1)
                    dq(w, wt)
                    w_c.release(1)
                    xs(cg, kb == 0)
                    xs(cg, kb == 1)
                ycopy(cg, o, qr)
            o_p.release(1)

    shim = [Tile(j, 0) for j in range(cols)]
    workers, w_prods, x_prods, o_conses = [], [], [], []
    for j in range(cols):
        of_w = ObjectFifo(u32(ROWS * BW), name=f"w{j}", depth=2)
        w_prods.append(of_w.prod(tile=shim[j]))
        w_cores = of_w.cons().split([BW * i for i in range(ROWS)], obj_types=[t["blk"]] * ROWS,
                                    names=[f"w{j}_{i}" for i in range(ROWS)])
        # x (phase A) / 4 copies of h (phase B) held in the mem tile, sent 8 times
        of_xin = ObjectFifo(u32(X_COL), name=f"xin{j}", depth=1)
        x_prods.append(of_xin.prod(tile=shim[j]))
        of_x = of_xin.cons().forward(obj_type=u32(X_COL), depth=1, name=f"x{j}", repeat_count=XREP)
        of_x._consumer_obj_type = np_ndarray_type_of(t["xe"])
        of_o = ObjectFifo(u32(ROWS * OE), name=f"o{j}", depth=1)
        o_conses.append(of_o.cons(tile=shim[j]))
        o_cores = of_o.prod().join([OE * i for i in range(ROWS)], obj_types=[t["oe"]] * ROWS,
                                   names=[f"o{j}_{i}" for i in range(ROWS)])
        for p in range(ROWS):
            wt = iron.Buffer(type=t["wt"], name=f"wt_{j}_{p}")
            cg = iron.Buffer(type=t["c"], name=f"cg_{j}_{p}")
            cu = iron.Buffer(type=t["c"], name=f"cu_{j}_{p}")
            workers.append(Worker(core_fn, [w_cores[p].cons(), of_x.cons(depth=2), o_cores[p].prod(), k["mm"], k["zero"],
                                            k["dq"], k["h"], k["y16" if y16 else "y32"], wt, cg, cu]))

    O_COL = o_col(y16)
    W_ALL, X_ALL, O_ALL = cols * EXPERT_WORDS, cols * X_COL, cols * O_COL
    mat = MAT_BLOCKS * BW

    def tap_wa(j, r, m):  # phase A: blocks (row block 4p + r, kb) of matrix m, kb outer
        return TensorAccessPattern((W_ALL,), j * EXPERT_WORDS + m * mat + r * 8 * BW, [8, ROWS, 2, BW // 2],
                                   [BW, 32 * BW, BW // 2, 1])

    def tap_wb(j):  # phase B: core p's 32 down blocks (row blocks 16p + rb, kb) are contiguous
        return TensorAccessPattern((W_ALL,), j * EXPERT_WORDS + 2 * mat, [32, ROWS, 2, BW // 2],
                                   [BW, 32 * BW, BW // 2, 1])

    def tap_x(j):  # x's 32 elements (the mem tile sends them 8 times: r 4 x gate / up)
        return TensorAccessPattern((X_ALL,), j * X_COL, [X_COL // 1024, 1024], [1024, 1])

    def tap_h_drain(j):  # element [p 4][sub 4][1024] -> h[p = 2 kb + pp][sub][1024], linear
        return TensorAccessPattern((O_ALL,), j * O_COL, [H_STAGE // 512, 512], [512, 1])

    def tap_h_fill(j):  # down's x elements (kb, sub) = h[kb][pp 2][sub][576] (one copy)
        return TensorAccessPattern((O_ALL,), j * O_COL, [2, 4, 2, 576], [8192, 1024, 4096, 1])

    def tap_y(j):  # elements q: [p 4][tok 64][128 bf16 | 64 f32] -> y[tok][512 p + 128 q | 64 q + c] (words)
        if y16:
            return TensorAccessPattern((O_ALL,), j * O_COL + H_STAGE, [4, ROWS, TM, 64], [64, 256, H // 2, 1])
        return TensorAccessPattern((O_ALL,), j * O_COL + H_STAGE, [8, ROWS, TM, 64], [64, 512, H, 1])

    def sequence(w, x, o, w_hs, x_hs, o_hs):
        # round robin over the columns: a channel queues few tasks, and a full queue stalls
        # the whole command stream (columns would run one after another)
        tg = TaskGroup()
        for j in range(cols):
            x_hs[j].fill(x, tap_x(j), group=tg)
        for r in range(4):
            for m in range(2):
                for j in range(cols):
                    w_hs[j].fill(w, tap_wa(j, r, m), group=tg)
        for j in range(cols):
            o_hs[j].drain(o, tap_h_drain(j), wait=True, group=tg)
        tg.finish()
        tg = TaskGroup()
        for j in range(cols):
            for _ in range(4):  # 4 copies fill the mem tile object
                x_hs[j].fill(o, tap_h_fill(j), group=tg)
            w_hs[j].fill(w, tap_wb(j), group=tg)
            o_hs[j].drain(o, tap_y(j), wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [u32(W_ALL), u32(X_ALL), u32(O_ALL), w_prods, x_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# ---------------------------------------------------------------- host side helpers


def tile_x(x):
    """x float [<= 64][2048] -> uint32 [X_COL]: bfp16ebs8 elements [kb 8][sub 4] of tiles
    [kt 32][mi 2] (8 rows' blocks of 8 k), rounded to nearest even."""
    from aie.utils import bfp

    xp = np.zeros((TM, H), np.float32)
    xp[: len(x)] = x
    s = xp.reshape(TM // 16, 2, 8, 8, 32, 8)  # sub, mi, m, kb, kt, k
    s = np.ascontiguousarray(s.transpose(3, 0, 4, 1, 2, 5))  # kb, sub, kt, mi, m, k
    return bfp.encode(s.reshape(-1, 8), rounding="conv_even").reshape(-1).view(np.uint32)


def gather_y(o, cols, y16):
    from ml_dtypes import bfloat16

    y = np.ascontiguousarray(np.asarray(o).reshape(cols, o_col(y16))[:, H_STAGE:])
    return (y.view(bfloat16).astype(np.float32) if y16 else y.view(np.float32)).reshape(cols, TM, H)


def _argparser():
    p = argparse.ArgumentParser(prog="expert_pf2")
    add_compile_args(p, with_elf=True)
    p.add_argument("--cols", type=int, default=1)
    p.add_argument("--myllm", default="models/triskelor/qwen4-35b-a3b")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--n", type=int, default=TM, help="tokens per expert (rest zero)")
    p.add_argument("--y16", type=int, default=1, help="y in bf16 (else f32)")
    p.add_argument("--bench", type=int, default=0)
    return p


def _kwargs(o):
    return dict(cols=o.cols, y16=o.y16, debug=int(os.environ.get("GP_DEBUG", "0")), group=Q4G)


def _run_and_verify(o):
    sys.path.insert(0, HERE)
    from expert_pf import load_experts, reference
    from gemm_pf import x_seen

    rng = np.random.default_rng(0)
    w = load_experts(o.myllm, o.layer, list(range(o.cols)))
    xs = [(rng.standard_normal((o.n, H)) * 0.5 * (1 + j)).astype(np.float32) for j in range(o.cols)]
    w_t = iron.tensor(w, device="npu")
    x_t = iron.tensor(np.concatenate([tile_x(x) for x in xs]), device="npu")
    o_t = iron.zeros((o.cols * o_col(o.y16),), dtype=np.uint32, device="npu")
    expert_pf2(w_t, x_t, o_t, **_kwargs(o))
    got = gather_y(o_t.numpy(), o.cols, o.y16).astype(np.float64)
    worst = 0
    for j in range(o.cols):
        ref = reference(w.reshape(o.cols, -1)[j], np.asarray(x_seen(xs[j]), np.float64))
        g = got[j, : o.n]
        err = np.sqrt(((g - ref) ** 2).sum() / (ref ** 2).sum())
        worst = max(worst, err)
        print(f"col {j}: rel rms err {err:.4g}")
    print("PASS!" if worst < 0.02 else "FAIL", f"worst {worst:.4g}")
    if o.bench:
        from aie.utils.benchmark import print_benchmark, run_iters

        r = run_iters(expert_pf2, w_t, x_t, o_t, warmup=3, iters=o.bench, **_kwargs(o))
        print_benchmark(r)
        tu = (r.npu or r.dispatch or r.e2e).median_us
        flop = 2 * 3 * I * H * TM * o.cols
        print(f"{o.cols} experts x {TM} tokens: {tu:.1f} us, {flop / tu / 1e6:.2f} TFLOP/s, weights {w.nbytes / tu / 1e3:.1f} GB/s")


def main():
    o = _argparser().parse_args()
    run_design_cli(expert_pf2, o, compile_kwargs=_kwargs, run_and_verify=_run_and_verify,
                   device=lambda x: device_from_args(x, n_cols=None), validate=lambda o: None)


if __name__ == "__main__":
    main()
