"""Export the Qwen4 vision encoder (model.visual.*) to <myllm dir>/vision.bin + vision.json.

Every tensor is stored as in the checkpoint (bf16, row-major, nn.Linear weights [out][in]), each at a
4 KiB aligned offset. vision.json holds the vision config, the image ids of the text config and the
tensor table {name without "model.visual.": {offset, shape, dtype}}.

Usage: python export_vision.py <checkpoint dir> <myllm dir>
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import Checkpoint, Section  # noqa: E402

PREFIX = "model.visual."


def main():
    ck_dir, out = sys.argv[1], sys.argv[2]
    ck = Checkpoint(ck_dir)
    with open(os.path.join(ck_dir, "config.json")) as f:
        cfg = json.load(f)
    names = sorted(n for n in ck.weight_map if n.startswith(PREFIX))
    sec = Section(os.path.join(out, "vision.bin"))
    table = {}
    for n in names:
        info = ck.info(n)
        a = ck.raw(n)
        off = sec.write(a)
        table[n[len(PREFIX):]] = {"offset": off, "shape": list(a.shape), "dtype": info["dtype"]}
    meta = sec.close()
    vc = dict(cfg["vision_config"])
    vc.setdefault("rope_theta", 10000.0)
    hdr = {
        "vision_config": vc,
        "image_token_id": cfg["image_token_id"],
        "video_token_id": cfg["video_token_id"],
        "vision_start_token_id": cfg["vision_start_token_id"],
        "vision_end_token_id": cfg["vision_end_token_id"],
        "file": meta,
        "tensors": table,
    }
    with open(os.path.join(out, "vision.json"), "w") as f:
        json.dump(hdr, f, indent=1)
    print(f"{len(names)} tensors, {meta['bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
