"""Convert the Qwen4 35B-A3B bf16 checkpoint (text part) to the engine's .myllm directory.

Output (all sections 4 KiB aligned):
  header.json   config, tensor table (file, offset, nbytes, format, shape), section layouts, checksums
  core.bin      always-in-RAM weights: attention / DeltaNet / indexer / hyper-connection / shared
                expert / PLE projections / lm_head as q4nx, routers and small gates as bf16,
                norms / conv / A_log / dt_bias in their original dtype
  experts.bin   40 x 256 experts, q4nx, each one contiguous block gate|up|down (1,966,080 B = 480 x 4 KiB)
                at offset ((layer * 256) + expert) * EXPERT_BYTES
  embed.bin     token embedding, bf16, one 4 KiB row per token
  ngram.bin     n-gram embedding (16 heads, ids already include head offsets):
                  int8 (default): 130-byte records (128 x int8 + bf16 scale), 31 per 4 KiB page,
                                  so a record never crosses a page: page = id // 31, at (id % 31) * 130
                  bf16:           256-byte records, 16 per page
  mtp.bin       (with --mtp) the MTP layer, same rules as core.bin
  mtp_experts.bin (with --mtp) the MTP layer's experts, same layout as experts.bin
  Only the MTP into an existing export: --sections '' --mtp

q4nx matrices use canonical block order (see q4nx.py). Reads the safetensors files
directly (no torch); peak RAM stays around 1-2 GB.

Usage:
  python export_weights.py <checkpoint dir> <out dir> [--sections core,experts,embed,ngram]
                           [--ngram-format int8|bf16] [--mtp] [--check]
                           [--quant minmax|opt|opt-mag|opt-unb] [--workers N]

--quant opt searches the per-group scale/min that minimize the squared error (q4nx.quantize_opt,
~30x slower than min-max, hence --workers processes). The byte layout is the same either way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4nx  # noqa: E402

ALIGN = 4096
QUANT = "minmax"  # set by --quant
POOL = None  # concurrent.futures.ProcessPoolExecutor, set by --workers > 1
ROWS_PER_JOB = 512
D_TYPES = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}
LM = "model.language_model."

# 2-D weights kept in bf16 even when their shape fits q4nx: routing decisions and tiny gates.
KEEP_BF16 = [
    r"\.mlp\.gate\.weight$",  # MoE router (256 x 2048)
    r"\.shared_expert_gate\.weight$",  # 1 x 2048
    r"\.block_inject_weight\.weight$",  # 4 x 8192
    r"\.in_proj_a\.weight$",  # DeltaNet decay input (32 x 2048)
    r"\.in_proj_b\.weight$",  # DeltaNet beta input (32 x 2048)
]


# ------------------------------------------------------------------ quantization jobs


def _qjob(w: np.ndarray, method: str) -> np.ndarray:
    """Quantize + pack rows of W (float32 or bf16 bits); module-level so worker processes can run it."""
    if w.dtype == np.uint16:
        w = q4nx.bf16_bits_to_f32(w)
    w = np.asarray(w, dtype=np.float32)
    if method == "opt":
        q = q4nx.quantize_opt(w)
    elif method == "opt-mag":
        q = q4nx.quantize_opt(w, weighting="mag")
    elif method == "opt-unb":
        q = q4nx.quantize_opt(w, fit="unbiased")
    else:
        q = q4nx.quantize(w)
    return q4nx.pack(*q)


def qpack(w: np.ndarray) -> np.ndarray:
    """q4nx blocks of W[N, K] in canonical order, using QUANT and the worker pool."""
    n, k = w.shape
    step = max(q4nx.M_TILE, ROWS_PER_JOB // q4nx.M_TILE * q4nx.M_TILE)
    chunks = [w[r : r + step] for r in range(0, n, step)]
    if POOL is None or len(chunks) == 1:
        parts = [_qjob(np.asarray(c), QUANT) for c in chunks]
    else:
        parts = list(POOL.map(_qjob, [np.ascontiguousarray(c) for c in chunks], [QUANT] * len(chunks)))
    return np.concatenate(parts, axis=0).reshape(-1)


def _expert_job(gu: np.ndarray, dn: np.ndarray, I: int, method: str):
    """One expert: gate, up, down blocks (bf16 bits in)."""
    return [_qjob(gu[:I], method).reshape(-1), _qjob(gu[I:], method).reshape(-1), _qjob(dn, method).reshape(-1)]


# ------------------------------------------------------------------ safetensors


class Checkpoint:
    """Lazy reader for a sharded safetensors checkpoint (memory-mapped, no torch)."""

    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._headers: dict[str, tuple[int, dict]] = {}
        self._maps: dict[str, np.memmap] = {}

    def _header(self, fname: str):
        if fname not in self._headers:
            with open(os.path.join(self.path, fname), "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                self._headers[fname] = (8 + n, json.loads(f.read(n)))
        return self._headers[fname]

    def available(self, name: str) -> bool:
        return os.path.exists(os.path.join(self.path, self.weight_map[name]))

    def info(self, name: str) -> dict:
        return self._header(self.weight_map[name])[1][name]

    def raw(self, name: str) -> np.ndarray:
        """The tensor as stored (bf16 as uint16), memory-mapped."""
        fname = self.weight_map[name]
        base, hdr = self._header(fname)
        t = hdr[name]
        if fname not in self._maps:
            self._maps[fname] = np.memmap(os.path.join(self.path, fname), dtype=np.uint8, mode="r")
        a, b = t["data_offsets"]
        return self._maps[fname][base + a : base + b].view(D_TYPES[t["dtype"]]).reshape(t["shape"])

    def f32(self, name: str) -> np.ndarray:
        t = self.info(name)
        r = self.raw(name)
        return q4nx.bf16_bits_to_f32(r) if t["dtype"] == "BF16" else np.asarray(r, np.float32)


# ------------------------------------------------------------------ output


class Section:
    """An output file written sequentially with 4 KiB alignment and a running checksum."""

    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "wb")
        self.pos = 0
        self.h = hashlib.blake2b(digest_size=16)

    def write(self, data: bytes | np.ndarray, align: bool = True) -> int:
        if align and self.pos % ALIGN:
            self._raw(b"\0" * (ALIGN - self.pos % ALIGN))
        at = self.pos
        self._raw(memoryview(np.ascontiguousarray(data)).cast("B") if isinstance(data, np.ndarray) else data)
        return at

    def _raw(self, b):
        self.f.write(b)
        self.h.update(b)
        self.pos += len(b)

    def close(self) -> dict:
        if self.pos % ALIGN:
            self._raw(b"\0" * (ALIGN - self.pos % ALIGN))
        self.f.close()
        return {"file": os.path.basename(self.path), "bytes": self.pos, "blake2b": self.h.hexdigest()}


def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b**2)), 1e-30))


# ------------------------------------------------------------------ sections


def is_text(name: str, mtp: bool) -> bool:
    if "visual" in name:
        return False
    if name.startswith("mtp."):
        return mtp
    return True


def export_dense(ck: Checkpoint, names: list[str], sec: Section, table: dict, check: bool, log):
    """core.bin / mtp.bin: q4nx where the shape allows, otherwise the stored dtype."""
    for i, name in enumerate(names):
        t = ck.info(name)
        shape = t["shape"]
        quant = (
            len(shape) == 2
            and t["dtype"] == "BF16"
            and shape[0] % q4nx.M_TILE == 0
            and shape[1] % q4nx.K_TILE == 0
            and not any(re.search(p, name) for p in KEEP_BF16)
        )
        if quant:
            w = ck.f32(name)
            blocks = qpack(w)
            at = sec.write(blocks)
            entry = {"format": "q4nx", "shape": shape, "offset": at, "nbytes": int(blocks.nbytes)}
            if check:
                c, s, m = q4nx.unpack(blocks, *shape)
                entry["rel_rms_err"] = round(rel_rms(q4nx.dequantize(c, s, m), w), 5)
        else:
            r = np.ascontiguousarray(ck.raw(name))
            at = sec.write(r)
            entry = {"format": t["dtype"].lower(), "shape": shape, "offset": at, "nbytes": int(r.nbytes)}
        entry["file"] = os.path.basename(sec.path)
        table[name] = entry
        if i % 50 == 0 or quant and np.prod(shape) > 50_000_000:
            log(f"  [{i + 1}/{len(names)}] {name} {shape} -> {entry['format']}"
                + (f" err {entry['rel_rms_err']}" if "rel_rms_err" in entry else ""))


def export_experts(ck: Checkpoint, cfg: dict, sec: Section, check: bool, log, prefix: str = LM, n_layers=None) -> dict:
    """experts.bin (prefix LM) or mtp_experts.bin (prefix "mtp.", 1 layer): same layout."""
    L, E = cfg["num_hidden_layers"] if n_layers is None else n_layers, cfg["num_experts"]
    H, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
    parts = [("gate", I, H), ("up", I, H), ("down", H, I)]
    part_bytes = [q4nx.nbytes(n, k) for _, n, k in parts]
    expert_bytes = sum(part_bytes)
    assert expert_bytes % ALIGN == 0, expert_bytes
    errs = []
    t0 = time.time()
    for layer in range(L):
        gu = ck.raw(f"{prefix}layers.{layer}.mlp.experts.gate_up_proj")  # [E, 2I, H] bf16
        dn = ck.raw(f"{prefix}layers.{layer}.mlp.experts.down_proj")  # [E, H, I] bf16
        assert gu.shape == (E, 2 * I, H) and dn.shape == (E, H, I), (gu.shape, dn.shape)
        args = [(np.ascontiguousarray(gu[e]), np.ascontiguousarray(dn[e])) for e in range(E)]
        if POOL is None:
            results = [_expert_job(g, d, I, QUANT) for g, d in args]
        else:
            results = POOL.map(_expert_job, [a[0] for a in args], [a[1] for a in args], [I] * E, [QUANT] * E)
        for e, blocks3 in enumerate(results):
            mats = [gu[e, :I], gu[e, I:], dn[e]]
            at = None
            for (pname, n, k), w, blocks in zip(parts, mats, blocks3):
                pos = sec.write(blocks, align=(pname == "gate"))
                at = pos if at is None else at
                if check and e == 0:
                    errs.append(rel_rms(q4nx.dequantize(*q4nx.unpack(blocks, n, k)), q4nx.bf16_bits_to_f32(w)))
            assert at == (layer * E + e) * expert_bytes, (at, layer, e)
        done = layer + 1
        eta = (time.time() - t0) / done * (L - done)
        log(f"  experts layer {layer} done ({done}/{L}), eta {eta / 60:.1f} min")
    info = {
        "file": os.path.basename(sec.path),
        "format": "q4nx",
        "layers": L,
        "experts": E,
        "expert_bytes": expert_bytes,
        "parts": [
            {"name": p, "shape": [n, k], "offset": sum(part_bytes[:i]), "nbytes": part_bytes[i]}
            for i, (p, n, k) in enumerate(parts)
        ],
        "index": "offset = ((layer * experts) + expert) * expert_bytes",
    }
    if errs:
        info["rel_rms_err_expert0_mean"] = round(float(np.mean(errs)), 5)
    return info


def export_embed(ck: Checkpoint, sec: Section, log) -> dict:
    name = f"{LM}embed_tokens.weight"
    r = ck.raw(name)  # [V, H] bf16
    assert r.dtype == np.uint16 and r.shape[1] * 2 % ALIGN == 0, r.shape
    step = 16384
    at = None
    for i in range(0, r.shape[0], step):
        pos = sec.write(np.ascontiguousarray(r[i : i + step]), align=(i == 0))
        at = pos if at is None else at
    log(f"  embed {list(r.shape)} bf16")
    return {"file": os.path.basename(sec.path), "format": "bf16", "shape": list(r.shape), "offset": at,
            "row_bytes": r.shape[1] * 2}


def export_ngram(ck: Checkpoint, cfg: dict, sec: Section, fmt: str, log) -> dict:
    prefix = f"{LM}layers."
    shard_re = re.compile(r"ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    shards = sorted(
        ((int(m.group(1)), n) for n in ck.weight_map if n.startswith(prefix) and (m := shard_re.search(n))),
        key=lambda x: x[0],
    )
    assert len(shards) == cfg.get("split_ngram_parts", len(shards)), len(shards)
    dim = ck.info(shards[0][1])["shape"][1]
    rows_total = 0
    if fmt == "bf16":
        rec, per_page = dim * 2, ALIGN // (dim * 2)
        for _, n in shards:
            r = np.ascontiguousarray(ck.raw(n))
            sec.write(r, align=False)
            rows_total += r.shape[0]
        info = {"record_bytes": rec, "records_per_page": per_page}
    else:
        rec = dim + 2
        per_page = ALIGN // rec  # 31 for dim 128
        pad = ALIGN - per_page * rec
        carry = np.empty((0, dim), np.float32)
        for si, (_, n) in enumerate(shards):
            rows_total += ck.info(n)["shape"][0]
            x = np.concatenate([carry, q4nx.bf16_bits_to_f32(ck.raw(n))])
            last = si == len(shards) - 1
            full = len(x) // per_page * per_page if not last else -(-len(x) // per_page) * per_page
            if last and full > len(x):
                x = np.concatenate([x, np.zeros((full - len(x), dim), np.float32)])
            body, carry = x[:full], x[full:]
            amax = np.abs(body).max(axis=1)
            scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
            sb = q4nx.f32_to_bf16_bits(scale)
            sf = q4nx.bf16_bits_to_f32(sb)
            qv = np.clip(np.rint(body / sf[:, None]), -127, 127).astype(np.int8)
            recs = np.concatenate([qv.view(np.uint8), sb.astype("<u2").view(np.uint8).reshape(-1, 2)], axis=1)
            pages = recs.reshape(-1, per_page * rec)
            pages = np.concatenate([pages, np.zeros((len(pages), pad), np.uint8)], axis=1)
            sec.write(pages, align=False)
            if si % 16 == 0:
                log(f"  ngram shard {si}/{len(shards)}")
        info = {"record_bytes": rec, "records_per_page": per_page,
                "record": "int8[dim] then bf16 scale; value = int8 * scale"}
    log(f"  ngram {len(shards)} shards, dim {dim}, format {fmt}")
    meta = {}
    for key in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        n = next(n for n in ck.weight_map if n.endswith(f"ple.ple_embedding.{key}"))
        meta[key] = np.asarray(ck.raw(n)).tolist()
    return {"file": os.path.basename(sec.path), "format": fmt, "dim": dim, "shards": len(shards),
            "address": "page = id // records_per_page; byte = page * 4096 + (id % records_per_page) * record_bytes",
            "rows": rows_total, **info, **meta}


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--sections", default="core,experts,embed,ngram")
    ap.add_argument("--ngram-format", choices=["int8", "bf16"], default="int8")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--check", action="store_true", help="record quantization error per tensor")
    ap.add_argument("--quant", choices=["minmax", "opt", "opt-mag", "opt-unb"], default="minmax")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    o = ap.parse_args()
    global QUANT, POOL
    QUANT = o.quant
    if o.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        POOL = ProcessPoolExecutor(o.workers)

    os.makedirs(o.out, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    ck = Checkpoint(o.checkpoint)
    with open(os.path.join(o.checkpoint, "config.json")) as f:
        full_cfg = json.load(f)
    cfg = full_cfg["text_config"]
    sections = o.sections.split(",")

    head_path = os.path.join(o.out, "header.json")
    header = json.load(open(head_path)) if os.path.exists(head_path) else {}
    header.update({"format": "myllm-v2", "source": os.path.abspath(o.checkpoint), "config": cfg})
    header.setdefault("quant", {})
    for sname in sections:
        if sname:
            header["quant"][sname] = o.quant
    header.setdefault("tensors", {})
    header.setdefault("files", {})

    names = [n for n in ck.weight_map if is_text(n, o.mtp)]
    dense = [n for n in names if not re.search(r"(mlp\.experts\.|ngram_embedding\.|ple_embedding\.(layer_multipliers|ngram_heads)|embed_tokens\.)", n)]
    missing = sorted({ck.weight_map[n] for n in names if not ck.available(n)})
    if missing:
        sys.exit(f"checkpoint incomplete, missing {len(missing)} files, e.g. {missing[:3]}")

    if "core" in sections:
        log("core.bin")
        sec = Section(os.path.join(o.out, "core.bin"))
        header["tensors"] = {k: v for k, v in header["tensors"].items() if v.get("file") != "core.bin"}
        export_dense(ck, [n for n in dense if not n.startswith("mtp.")], sec, header["tensors"], o.check, log)
        header["files"]["core"] = sec.close()
    if o.mtp and any(n.startswith("mtp.") for n in dense):
        log("mtp.bin")
        sec = Section(os.path.join(o.out, "mtp.bin"))
        export_dense(ck, [n for n in dense if n.startswith("mtp.")], sec, header["tensors"], o.check, log)
        header["files"]["mtp"] = sec.close()
        log("mtp_experts.bin")
        sec = Section(os.path.join(o.out, "mtp_experts.bin"))
        header["mtp_experts"] = export_experts(ck, cfg, sec, o.check, log, prefix="mtp.",
                                               n_layers=full_cfg["text_config"].get("mtp_num_hidden_layers", 1))
        header["files"]["mtp_experts"] = sec.close()
        header["quant"]["mtp"] = o.quant
    if "experts" in sections:
        log("experts.bin")
        sec = Section(os.path.join(o.out, "experts.bin"))
        header["experts"] = export_experts(ck, cfg, sec, o.check, log)
        header["files"]["experts"] = sec.close()
    if "embed" in sections:
        log("embed.bin")
        sec = Section(os.path.join(o.out, "embed.bin"))
        header["embed"] = export_embed(ck, sec, log)
        header["files"]["embed"] = sec.close()
    if "ngram" in sections:
        log("ngram.bin")
        sec = Section(os.path.join(o.out, "ngram.bin"))
        header["ngram"] = export_ngram(ck, cfg, sec, o.ngram_format, log)
        header["files"]["ngram"] = sec.close()

    with open(head_path, "w") as f:
        json.dump(header, f, indent=1)
    total = sum(v["bytes"] for v in header["files"].values())
    log(f"done: {', '.join(f'{k} {v['bytes'] / 1e9:.2f} GB' for k, v in header['files'].items())}; total {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
