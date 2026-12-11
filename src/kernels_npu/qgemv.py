# qgemv.py - q4nx GEMV on the NPU at Qwen4 shapes.
#
# y[n] = sum_k W[n, k] * rmsnorm(x)[k] with W in q4nx (asymmetric 4-bit, group 32,
# bf16 scale + bf16 min, 32x256 blocks, ~5.0 bit/param). Uses mlir-aie's
# q4nx_lm_head kernel (flm_gemma4/q4nx_lm_head.cc). Grid and data movement
# follow amd/IRON iron/operators/flm/lm_head/op.py (Apache-2.0), minus the tanh
# softcap: the float32 accumulators are drained directly.
#
# x holds the token then its RMS weight (2*dim bf16). With an RMS weight of
# ones and the reference doing the same norm, this is a plain GEMV of the
# normalized token; the norm is one cheap pass per call.
#
# Weight layout (uint32 words of q4nx blocks): out-feature
# n = (slice*rows + row)*32 + m, slice = round*cols + col; block index of the
# k-th block of (slice,row) = (slice*k_blocks + k)*rows + row.
#
# Build: python qgemv.py -d npu2 --dim 2048 --out 4096 --cols 8 --rows 4 \
#            --xclbin-path=... --insts-path=...

import argparse
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.npdtypes import np_ndarray_type_get_shape
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernels import flm_gemma4
from aie.iron.kernels.quant import Q4NX_BLOCK_BYTES as BLOCK_BYTES
from aie.iron.kernels.quant import Q4NX_GROUP as GROUP
from aie.iron.kernels.quant import Q4NX_K_TILE as K_TILE
from aie.iron.kernels.quant import Q4NX_M_TILE as M_TILE
from aie.utils.hostruntime.argparse import add_compile_args, device_from_args
from aie.utils.hostruntime.cli import run_design_cli
from ml_dtypes import bfloat16

DEPTH = 2  # TaskGroups in flight in the sequence (a shim tile holds 16 BDs)


@iron.jit
def qgemv(
    w_in: In,
    x_in: In,
    y_out: Out,
    *,
    dim: CompileTime[int] = 2048,
    out: CompileTime[int] = 4096,
    cols: CompileTime[int] = 8,
    rows: CompileTime[int] = 4,
):
    k_blocks = dim // K_TILE
    rounds = out // (cols * rows * M_TILE)
    w_words = out * dim // (M_TILE * K_TILE) * BLOCK_BYTES // 4

    kernel = flm_gemma4.flm_gemma4_q4nx_lm_head(dim=dim, m_tile=M_TILE, k_tile=K_TILE, group=GROUP)
    w_blk_ty, x_ty, y_acc_ty, sums_ty, _ = kernel.q4nx_lm_head_block.arg_types()
    (w_blk,) = np_ndarray_type_get_shape(w_blk_ty)
    w_col_ty = np.ndarray[(rows, w_blk), np.dtype[bfloat16]]
    y_col_ty = np.ndarray[(rows, M_TILE), np.dtype[np.float32]]

    def core_fn(x_c, w_c, y_p, k_rms, k_zero, k_block, sums):
        x = x_c.acquire(1)
        k_rms(x, sums)
        for _ in range_(rounds):
            y = y_p.acquire(1)
            k_zero(y)
            for k in range_(k_blocks):
                w = w_c.acquire(1)
                k_block(w, x, y, sums, k)
                w_c.release(1)
            y_p.release(1)
        x_c.release(1)

    shim = [Tile(j, 0) for j in range(cols)]
    of_x = ObjectFifo(x_ty, name="x")
    x_prod = of_x.prod(tile=shim[0])

    workers, w_prods, y_conses = [], [], []
    for j in range(cols):
        of_w = ObjectFifo(w_col_ty, name=f"w{j}")
        w_prods.append(of_w.prod(tile=shim[j]))
        w_cores = of_w.cons().split(
            [w_blk * i for i in range(rows)],
            obj_types=[w_blk_ty] * rows,
            names=[f"w{j}_{i}" for i in range(rows)],
        )
        of_y = ObjectFifo(y_col_ty, name=f"y{j}")
        y_conses.append(of_y.cons(tile=shim[j]))
        y_cores = of_y.prod().join(
            [M_TILE * i for i in range(rows)],
            obj_types=[y_acc_ty] * rows,
            names=[f"y{j}_{i}" for i in range(rows)],
        )
        for i in range(rows):
            sums = iron.Buffer(type=sums_ty, name=f"sums_{i}_{j}")
            workers.append(
                Worker(
                    core_fn,
                    [
                        of_x.cons(),
                        w_cores[i].cons(),
                        y_cores[i].prod(),
                        kernel.q4nx_lm_head_rms,
                        kernel.q4nx_lm_head_zero,
                        kernel.q4nx_lm_head_block,
                        sums,
                    ],
                )
            )

    w_ty = np.ndarray[(w_words,), np.dtype[np.uint32]]
    xx_ty = np.ndarray[(2 * dim,), np.dtype[bfloat16]]
    y_ty = np.ndarray[(out,), np.dtype[np.float32]]
    n = rounds * cols
    y_taps = TensorAccessPattern.full((out,)).partition(n)
    w_taps = TensorAccessPattern.full((w_words,)).partition(n)

    def sequence(w, x, y, w_hs, x_h, y_hs):
        x_task = x_h.fill(x, managed=False)
        window = []
        for rnd in range(rounds):
            tg = TaskGroup()
            for col in range(cols):
                i = rnd * cols + col
                y_hs[col].drain(y, y_taps[i], wait=True, group=tg)
                w_hs[col].fill(w, w_taps[i], group=tg)
            window.append(tg)
            if len(window) > DEPTH:
                window.pop(0).finish()
        for tg in window:
            tg.finish()
        x_task.free()

    rt = Runtime(sequence, [w_ty, xx_ty, y_ty, w_prods, x_prod, y_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# ---------------------------------------------------------------- reference


def make_inputs(dim, out, rows, seed=1):
    rng = np.random.default_rng(seed)
    groups = K_TILE // GROUP
    n_blocks = out * dim // (M_TILE * K_TILE)
    params = np.concatenate(
        [rng.uniform(0, 0.02, (n_blocks, groups * M_TILE)), rng.uniform(-0.15, 0, (n_blocks, groups * M_TILE))],
        axis=1,
    ).astype(bfloat16).view(np.uint8)
    codes = rng.integers(0, 256, (n_blocks, M_TILE * K_TILE // 2), dtype=np.uint8)
    w = np.concatenate([params, codes], axis=1).view(np.uint32).reshape(-1)
    x = np.concatenate([rng.standard_normal(dim), np.ones(dim)]).astype(bfloat16)
    return w, x


def reference(w, x, dim, out, rows):
    from aie.iron.kernels.quant import q4nx_unpack

    k_blocks = dim // K_TILE
    blocks = np.asarray(w).view(np.uint8).reshape(-1, k_blocks, rows, BLOCK_BYTES).transpose(0, 2, 1, 3)
    grid = blocks.reshape(out // M_TILE, k_blocks, BLOCK_BYTES)
    codes, scales, mins = (p.transpose(0, 3, 1, 2).reshape(out, -1) for p in q4nx_unpack(grid))
    g = np.arange(dim) // GROUP
    wf = scales.astype(np.float64)[:, g] * codes + mins.astype(np.float64)[:, g]
    xf = np.asarray(x, np.float64)
    tok, rw = xf[:dim], xf[dim:]
    normed = tok / np.sqrt(np.mean(tok**2) + 1e-6) * rw
    return wf @ normed


def _argparser():
    p = argparse.ArgumentParser(prog="qgemv")
    add_compile_args(p, with_elf=True)
    p.add_argument("--dim", type=int, default=2048)
    p.add_argument("--out", type=int, default=4096)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--rows", type=int, default=4)
    return p


def _validate(o):
    if o.dim % K_TILE:
        sys.exit(f"--dim must be a multiple of {K_TILE}")
    if o.out % (o.cols * o.rows * M_TILE):
        sys.exit(f"--out must be a multiple of cols*rows*{M_TILE}")


def _kwargs(o):
    return dict(dim=o.dim, out=o.out, cols=o.cols, rows=o.rows)


def _run_and_verify(o):
    w, x = make_inputs(o.dim, o.out, o.rows)
    w_t = iron.tensor(w, device="npu")
    x_t = iron.tensor(x, device="npu")
    y_t = iron.zeros((o.out,), dtype=np.float32, device="npu")
    qgemv(w_t, x_t, y_t, **_kwargs(o))
    ref = reference(w, x, o.dim, o.out, o.rows)
    got = y_t.numpy().astype(np.float64)
    err = np.abs(got - ref).max() / np.abs(ref).max()
    print(f"max rel err {err:.4g}", "PASS!" if err < 0.025 else "FAIL")


def main():
    o = _argparser().parse_args()
    run_design_cli(
        qgemv,
        o,
        compile_kwargs=_kwargs,
        run_and_verify=_run_and_verify,
        device=lambda x: device_from_args(x, n_cols=None),
        validate=_validate,
    )


if __name__ == "__main__":
    main()
