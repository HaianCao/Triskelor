# gemm_pf.py - dense projections of Qwen4 in prefill on the NPU (kernels: aie/q4nx_gp.cc):
#
#   Y[T][N] = X[T][K] W^T,  W q4nx (blocks of 32 rows x 256 k; block (nb, kb) at nb * KTOT + kb)
#
# One call: 32 * 4 * cols rows (one 32-row block per core) x NT * TT tokens x KB k-blocks.
# Column j, core p: row block 4j + p of the call's row group.
#   w (shim -> mem tile -> split, one block per core per element): per token tile, the core's
#       KB blocks in order (re-read for every token tile; dequantized once per tile)
#   x (shim -> broadcast to the column's 4 cores; element = 16 tokens x 256 k, bfp16 tiled
#       [kt 32][mi 2][8][8]); per token tile: for kb: for sub in TT/16
#   o (cores -> join -> shim; element = TT x 32 f32 per core, row-major) written straight into
#       Y[t][N_TOT] at column 128 j + 32 p of the call's row group
# Runtime args (all base addresses are patched per call by the host):
#   w: the row group's blocks (KTOT per row block); x: [NT][KB][TT/16][2048] words; o: Y rows of
#   the call's token group, N_TOT floats per row.

import argparse
import os
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker, WorkerRuntimeBarrier
from aie.iron.controlflow import else_, if_, range_
from aie.iron.device import Tile
from aie.iron.kernels._common import _include_dirs, _make_extern
from aie.utils.hostruntime.argparse import add_compile_args, device_from_args
from aie.utils.hostruntime.cli import run_design_cli
from aie.dialects.arith import CmpIPredicate, cmpi, constant
from aie.extras.types import i32
from ml_dtypes import bfloat16

HERE = os.path.dirname(os.path.abspath(__file__))
KSRC = os.path.join(HERE, "aie", "q4nx_gp.cc")
AIE_KERNELS = os.path.join(os.environ.get("MLIR_AIE_DIR", "mlir-aie"), "aie_kernels")

ROWS = 4
Q4G = int(os.environ.get("Q4G", "32"))  # dense weights' group: 32 (5120-byte blocks) or 64 (4608)
BW = (5120 if Q4G == 32 else 4608) // 4  # words per q4nx block
XW = 16 * 256 * 9 // 8 // 4  # words per x element (bfp16ebs8)


def u32(n):
    return np.ndarray[(n,), np.dtype[np.uint32]]


def _obj_name(flags):
    import hashlib

    h = hashlib.sha1(open(KSRC, "rb").read() + " ".join(flags).encode()).hexdigest()[:10]
    return f"q4nx_gp_{h}.o"


def kernels(tt, debug=0):
    blk, xe = u32(BW), u32(XW)
    c = np.ndarray[(tt * 32,), np.dtype[np.float32]]
    wt = np.ndarray[(128 * 72,), np.dtype[np.uint8]]  # 128 bfp16ebs8 tiles of 8 x 8
    flags = [f"-DGP_TT={tt}", f"-DQ4G={Q4G}"] + ([f"-DGP_DEBUG={debug}"] if debug else [])
    first = _make_extern("gp_mm", KSRC, [xe, wt, c, np.int32], compile_flags=flags,
                         include_dirs=_include_dirs() + [AIE_KERNELS], object_file_name=_obj_name(flags))
    bind = first.object_file.bind
    c16 = np.ndarray[(tt * 32,), np.dtype[bfloat16]]
    return dict(mm=first, zero=bind("gp_zero", [c]), dq=bind("gp_dq", [blk, wt]), c16=bind("gp_c16", [c, c16]),
                pack=bind("gp_pack", [c, c]),
                types=dict(c=c, wt=wt, blk=blk, xe=xe, c16=c16))


# mode 0: dense projection (above). The low-rank pair of a hyper-connection (all 8 columns):
# mode 1 (hcd), W [256][8192] (ktot 32): column j = k quarter q = j // 2 (k-blocks 8q..8q+7) x
#   row half h = j % 2 (core p: row block 4h + p); x stream q from shim 2q to columns 2q, 2q+1;
#   x [q 4][ti][kb 8][sub][1152]; o [q 4][nt*tt][256] partial sums (the host adds the planes).
# mode 2 (hcu), W [8192][256] (ktot 1): core (j, p) row blocks 32 rb + 4j + p for rb < 8, i.e.
#   per rb the 1024-row group of mode 0; x [ti][sub][1152] sent 8 times; o [nt*tt][8192].
MODES = {1: dict(kb=8, ktot=32, ntot=256), 2: dict(kb=1, ktot=1, ntot=8192)}


def sizes(cols, kb, ktot, ntot, tt, nt, mode=0):
    w_all = {0: ROWS * cols, 1: 8, 2: 256}[mode] * ktot * BW
    planes = 4 if mode == 1 else 1
    x_all = planes * nt * kb * (tt // 16) * XW
    o_all = planes * nt * tt * ntot
    return w_all, x_all, o_all


@iron.jit
def gemm_pf(w_in: In, x_in: In, o_out: Out, *, cols: CompileTime[int] = 8, kb: CompileTime[int] = 8,
            ktot: CompileTime[int] = 8, ntot: CompileTime[int] = 1024, tt: CompileTime[int] = 128,
            nt: CompileTime[int] = 4, mode: CompileTime[int] = 0, unified: CompileTime[int] = 0,
            debug: CompileTime[int] = 0, group: CompileTime[int] = 32):
    if mode:
        assert cols == 8, "hc modes use all 8 columns"
        kb, ktot, ntot = MODES[mode]["kb"], MODES[mode]["ktot"], MODES[mode]["ntot"]
    k = kernels(tt, debug)
    t = k["types"]
    subs = tt // 16
    rbs = 8 if mode == 2 else 1  # output row blocks per core

    def tile_fn(w_c, x_c, o_p, mm, zero, dq, wt):
        o = o_p.acquire(1)
        zero(o)
        for b in range_(kb):
            w = w_c.acquire(1)
            dq(w, wt)
            w_c.release(1)
            for s in range_(subs):
                x = x_c.acquire(1)
                mm(x, wt, o, s)
                x_c.release(1)
        o_p.release(1)

    def core_fn(w_c, x_c, o_p, mm, zero, dq, wt):
        for ti in range_(nt * rbs):
            tile_fn(w_c, x_c, o_p, mm, zero, dq, wt)

    def core16_fn(w_c, x_c, o_p, mm, zero, dq, wt, c16, c):  # mode 2: y bf16
        for ti in range_(nt * rbs):
            zero(c)
            w = w_c.acquire(1)
            dq(w, wt)
            w_c.release(1)
            for s in range_(subs):
                x = x_c.acquire(1)
                mm(x, wt, c, s)
                x_c.release(1)
            o = o_p.acquire(1)
            c16(c, o)
            o_p.release(1)

    def ucore_fn(w_c, x_c, o_p, mm, zero, dq, wt, pack, c, rtp, bar):
        # unified: modes 0, 1 (rtp 0): tiles of kb = 8 blocks; mode 2 (rtp 1): per token tile 4
        # pairs of row blocks of one block each, packed to bf16 pairs
        bar.wait_for_value(1)
        up = rtp[0]
        bar.release_with_value(1)
        with if_(cmpi(CmpIPredicate.ne, up, constant(i32(), 0))) as br:
            for ti in range_(nt):
                for r in range_(4):
                    o = o_p.acquire(1)
                    for half in range(2):
                        acc = o if half == 0 else c
                        zero(acc)
                        w = w_c.acquire(1)
                        dq(w, wt)
                        w_c.release(1)
                        for s in range_(subs):
                            x = x_c.acquire(1)
                            mm(x, wt, acc, s)
                            x_c.release(1)
                    pack(o, c)
                    o_p.release(1)
        with else_(br):
            for ti in range_(nt):
                o = o_p.acquire(1)
                zero(o)
                for b in range_(8):
                    w = w_c.acquire(1)
                    dq(w, wt)
                    w_c.release(1)
                    for s in range_(subs):
                        x = x_c.acquire(1)
                        mm(x, wt, o, s)
                        x_c.release(1)
                o_p.release(1)

    if unified:
        xg = 2
    else:
        xg = {0: min(cols, int(os.environ.get("GP_XG", "8"))), 1: 2, 2: 8}[mode]  # columns per x stream
    shim = [Tile(j, 0) for j in range(cols)]
    workers, w_prods, x_prods, o_conses, rtps, bars = [], [], [], [], [], []
    for j in range(cols):
        of_w = ObjectFifo(u32(ROWS * BW), name=f"w{j}", depth=2)
        w_prods.append(of_w.prod(tile=shim[j]))
        w_cores = of_w.cons().split([BW * i for i in range(ROWS)], obj_types=[t["blk"]] * ROWS,
                                    names=[f"w{j}_{i}" for i in range(ROWS)])
        if j % xg == 0:  # one x stream per xg columns, from the group's first shim
            of_x = ObjectFifo(t["xe"], name=f"x{j}", depth=int(os.environ.get("GP_XD", "2")))
            x_prods.append(of_x.prod(tile=shim[j]))
        oc = tt * 32
        bf_out = mode == 2 and not unified
        ot = t["c16"] if bf_out else t["c"]
        of_o = ObjectFifo(np.ndarray[(ROWS * oc,), np.dtype[bfloat16]] if bf_out else u32(ROWS * oc),
                          name=f"o{j}", depth=1)
        o_conses.append(of_o.cons(tile=shim[j]))
        # core element: tiles [tt/8][4 nt][8 m][8 n] -> row-major [tt][32] in the mem tile
        retile = TensorAccessPattern((oc,), 0, [tt // 8, 4, 8, 8], [256, 8, 32, 1])
        o_cores = of_o.prod().join([oc * i for i in range(ROWS)], obj_types=[ot] * ROWS,
                                   names=[f"o{j}_{i}" for i in range(ROWS)], from_stream=[retile] * ROWS)
        for p in range(ROWS):
            wt = iron.Buffer(type=t["wt"], name=f"wt_{j}_{p}")
            args = [w_cores[p].cons(), of_x.cons(), o_cores[p].prod(), k["mm"], k["zero"], k["dq"], wt]
            if unified:
                rtp = iron.Buffer(np.ndarray[(1,), np.dtype[np.int32]], name=f"rtp_{j}_{p}",
                                  initial_value=np.array([0], dtype=np.int32), use_write_rtp=True)
                bar = WorkerRuntimeBarrier()
                rtps.append(rtp), bars.append(bar)
                args += [k["pack"], iron.Buffer(type=t["c"], name=f"c_{j}_{p}"), rtp, bar]
                workers.append(Worker(ucore_fn, args))
            elif mode == 2:
                args += [k["c16"], iron.Buffer(type=t["c"], name=f"c_{j}_{p}")]
                workers.append(Worker(core16_fn, args))
            else:
                workers.append(Worker(core_fn, args))

    W_ALL, X_ALL, O_ALL = sizes(cols, kb, ktot, ntot, tt, nt, mode)
    if unified and mode == 2:
        O_ALL //= 2  # bf16 pairs in u32 words
    XT = kb * subs * XW  # x words of one token tile

    def tap_w(j):  # one token tile
        if mode == 2:  # for rb: the 4 cores' blocks 32 rb + 4j + p
            return TensorAccessPattern((W_ALL,), 4 * j * BW, [rbs, ROWS, 2, BW // 2], [32 * BW, BW, BW // 2, 1])
        # for b < kb: the 4 cores' blocks (row block nb + p, k-block kb0 + b)
        nb, kb0 = (4 * j, 0) if mode == 0 else (4 * (j % 2), 8 * (j // 2))
        return TensorAccessPattern((W_ALL,), (nb * ktot + kb0) * BW, [kb, ROWS, 2, BW // 2],
                                   [BW, ktot * BW, BW // 2, 1])

    def tap_x(g, ti):  # x stream g, one token tile's elements (mode 2: 8 times)
        if mode == 2:
            return TensorAccessPattern((X_ALL,), ti * XT, [rbs, XT // 1024, 1024], [0, 1024, 1])
        return TensorAccessPattern((X_ALL,), ((g if mode == 1 else 0) * nt + ti) * XT, [XT // 1024, 1024], [1024, 1])

    def tap_o(j, ti):  # stream [rb][p 4][tt][32]
        if os.environ.get("GP_OLIN"):  # timing experiment: contiguous (wrong layout)
            n = ROWS * tt * 32
            return TensorAccessPattern((O_ALL,), (ti * cols + j) * n, [n // 1024, 1024], [1024, 1])
        if mode == 2 and unified:  # pairs r (rb 2r, 2r + 1) -> words Y2[ti tt + tok][r 4][128 j + 32 p + c]
            return TensorAccessPattern((O_ALL,), ti * tt * 4096 + j * 128, [4, ROWS, tt, 32], [1024, 32, 4096, 1])
        if mode == 2:  # -> Y[ti tt + tok][1024 rb + 128 j + 32 p + c]
            return TensorAccessPattern((O_ALL,), ti * tt * ntot + j * 128, [rbs, ROWS, tt, 32],
                                       [1024, 32, ntot, 1])
        off = ti * tt * ntot + j * 128  # -> Y[ti tt + tok][128 j + 32 p + c]
        if mode == 1:  # -> plane q, Y[ti tt + tok][128 h + 32 p + c]
            off = (j // 2) * nt * tt * ntot + ti * tt * ntot + (j % 2) * 128
        return TensorAccessPattern((O_ALL,), off, [ROWS, tt, 32], [32, ntot, 1])

    def sequence(w, x, o, w_hs, x_hs, o_hs):
        if unified:
            for rtp in rtps:
                rtp[0] = 1 if mode == 2 else 0
            for bar in bars:
                bar.set(1)
        tg = TaskGroup()
        if os.environ.get("GP_COLMAJOR") and mode == 0:  # the old order (column by column)
            order = [(j, ti) for j in range(cols) for ti in range(nt)]
        else:  # round-robin over the columns: a shim channel queues only a few tasks
            order = [(j, ti) for ti in range(nt) for j in range(cols)]
        for j, ti in order:
            if j % xg == 0:
                x_hs[j // xg].fill(x, tap_x(j // xg, ti), group=tg)
            w_hs[j].fill(w, tap_w(j), group=tg)
        for j, ti in order:
            o_hs[j].drain(o, tap_o(j, ti), wait=True, group=tg)
        tg.finish()

    o_ty = np.ndarray[(O_ALL,), np.dtype[bfloat16]] if mode == 2 and not unified else u32(O_ALL)
    rt = Runtime(sequence, [u32(W_ALL), u32(X_ALL), o_ty, w_prods, x_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# ---------------------------------------------------------------- host side helpers


def tile_x(x, kb, tt, nt):
    """x float [<= nt*tt][kb*256] -> uint32 [nt][kb][tt/16][1152]: bfp16ebs8 tiles [kt 32][mi 2]
    of 8 rows' blocks (8 k each), rounded to nearest even."""
    from aie.utils import bfp

    xp = np.zeros((nt * tt, kb * 256), np.float32)
    xp[: len(x)] = x
    s = xp.reshape(nt, tt // 16, 2, 8, kb, 32, 8)  # ti, sub, mi, m, b, kt, k
    s = np.ascontiguousarray(s.transpose(0, 4, 1, 5, 2, 3, 6))  # ti, b, sub, kt, mi, m, k
    return bfp.encode(s.reshape(-1, 8), rounding="conv_even").reshape(-1).view(np.uint32)


def x_seen(x):
    """What the kernel reads of x: bfp16ebs8 blocks of 8 k, nearest even."""
    from aie.utils import bfp

    return bfp.quantize(np.asarray(x, np.float32).reshape(-1, 8), rounding="conv_even").reshape(np.shape(x))


def load_tensor(myllm, name):
    import json

    h = json.load(open(os.path.join(myllm, "header.json")))
    t = h["tensors"][name]
    mm = np.memmap(os.path.join(myllm, t["file"]), np.uint8, "r")
    return np.asarray(mm[t["offset"]:t["offset"] + t["nbytes"]]), t["shape"]


def _argparser():
    p = argparse.ArgumentParser(prog="gemm_pf")
    add_compile_args(p, with_elf=True)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--kb", type=int, default=8)
    p.add_argument("--ktot", type=int, default=8)
    p.add_argument("--ntot", type=int, default=1024)
    p.add_argument("--tt", type=int, default=128)
    p.add_argument("--nt", type=int, default=4)
    p.add_argument("--myllm", default="models/triskelor/qwen4-35b-a3b")
    p.add_argument("--tensor", default="model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    p.add_argument("--mode", type=int, default=0, help="0 dense, 1 hc down, 2 hc up")
    p.add_argument("--unified", type=int, default=1, help="one xclbin for all modes (mode a runtime parameter)")
    p.add_argument("--bench", type=int, default=0)
    return p


def _kwargs(o):
    return dict(cols=o.cols, kb=o.kb, ktot=o.ktot, ntot=o.ntot, tt=o.tt, nt=o.nt, mode=o.mode, unified=o.unified,
                debug=int(os.environ.get("GP_DEBUG", "0")), group=Q4G)


def _run_and_verify(o):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    import q4nx

    T = o.nt * o.tt
    rng = np.random.default_rng(0)
    if o.mode:
        hc = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_"
        blob, shape = load_tensor(o.myllm, hc + ("down" if o.mode == 1 else "up") + ".weight")
        N, K = shape
        wb = blob
        x = (rng.standard_normal((T, K)) * 0.5).astype(np.float32)
        if o.mode == 1:
            xt = np.concatenate([tile_x(x[:, q * 2048:(q + 1) * 2048], 8, o.tt, o.nt) for q in range(4)])
        else:
            xt = tile_x(x, 1, o.tt, o.nt)
        planes = 4 if o.mode == 1 else 1
    else:
        if not (o.ktot == o.kb and o.ntot == 128 * o.cols):
            print("built; the test needs --ktot == --kb and --ntot == 128 * --cols")
            return
        blob, shape = load_tensor(o.myllm, o.tensor)
        N, K = 128 * o.cols, o.kb * 256
        assert shape[1] == K, shape
        wb = blob[: N * K // (32 * 256) * BW * 4]
        x = (rng.standard_normal((T, K)) * 0.5).astype(np.float32)
        xt = tile_x(x, o.kb, o.tt, o.nt)
        planes = 1
    W = q4nx.dequantize(*q4nx.unpack(wb, N, K)).astype(np.float64)
    w_t = iron.tensor(wb.view(np.uint32).copy(), device="npu")
    x_t = iron.tensor(xt, device="npu")
    o_t = iron.zeros((planes * T * N // (2 if o.mode == 2 else 1),), dtype=np.uint32, device="npu")
    gemm_pf(w_t, x_t, o_t, **_kwargs(o))
    got = np.asarray(o_t.numpy())
    if o.mode == 2 and o.unified:  # words [T][r 4][1024] = (Y[t][2048 r + i], Y[t][2048 r + 1024 + i])
        got = got.view(bfloat16).astype(np.float32).reshape(T, 4, 1024, 2).transpose(0, 1, 3, 2)
    else:
        got = got.view(bfloat16).astype(np.float32) if o.mode == 2 else got.view(np.float32)
    got = got.reshape(planes, T, N).sum(0).astype(np.float64)
    ref = np.asarray(x, np.float64) @ W.T
    err = np.sqrt(((got - ref) ** 2).sum() / (ref ** 2).sum())
    rows = np.sqrt(((got - ref) ** 2).sum(0) / (ref ** 2).sum(0))
    print(f"rel rms err {err:.4g} (worst row {rows.max():.4g})")
    print("PASS!" if err < 0.02 else "FAIL")
    if o.bench:
        from aie.utils.benchmark import print_benchmark, run_iters

        r = run_iters(gemm_pf, w_t, x_t, o_t, warmup=3, iters=o.bench, **_kwargs(o))
        print_benchmark(r)
        tu = (r.npu or r.dispatch or r.e2e).median_us
        flop = 2 * N * K * T
        print(f"{N} x {K} x {T} tokens: {tu:.1f} us, {flop / tu / 1e6:.2f} TFLOP/s")


def main():
    o = _argparser().parse_args()
    run_design_cli(gemm_pf, o, compile_kwargs=_kwargs, run_and_verify=_run_and_verify,
                   device=lambda x: device_from_args(x, n_cols=None), validate=lambda o: None)


if __name__ == "__main__":
    main()
