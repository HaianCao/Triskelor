"""MTP (multi-token prediction) head of Qwen4 35B-A3B, numpy reference, and its acceptance rate.

There is no public reference implementation of this module (transformers drops the mtp.* tensors),
so the forward below is inferred from the tensor shapes and the vLLM kernel note ("Qwen4Exp MTP:
pre-FC norms of different widths feeding separate FC GEMMs", Gemma-style 1 + w norms):

  hn  = rms_norm(hidden, pre_fc_norm_hidden)      hidden = main model's last layer output, all hc streams [4H]
  en  = rms_norm(embed(next token), pre_fc_norm_embedding)
  x   = fc_embedding(en) + fc_hidden(hn)          per stream (variant "stream") or on the stream mean ("mean")
  x   = one decoder layer (attention + MoE, own hc mixers and KV cache)
  logits = lm_head(mtp.hyper_connection_mixer(x))

The unknowns are variants (--norm, --combine, --pos); the right one is the one with a high acceptance rate.
Position t of the MTP uses the main hidden at t and token t+1, and predicts token t+2.

Usage (torch-venv not needed; tools-venv):
  python tools/mtp_ref.py <checkpoint> --main DIR --texts en vi code [--n 256] [--variants all|NAME,...]
DIR holds NAME.hid.npy (triskelor --ppl --hidden) and NAME.top1.npy; ids come from _data/ppl/NAME.ids.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ref_model import F32, Config, HFWeights, LayerState, MyllmWeights, RefModel, linear, rms_norm  # noqa: E402

MTP_NAMES = ("layers.", "hyper_connection_mixer.", "fc_", "pre_fc_")


class MtpWeights(HFWeights):
    """mtp.* for the MTP layer and its mixers; embed_tokens / lm_head from the main model."""

    def _full(self, name):
        if name == "lm_head.weight":
            return name
        if name.startswith(MTP_NAMES):
            return "mtp." + name
        return self.lm + name


class MtpMyllmWeights(MyllmWeights):
    """The same names from an exported .myllm (mtp.bin + mtp_experts.bin, export_weights.py --mtp)."""

    def _full(self, name):
        if name == "lm_head.weight":
            return name
        if name.startswith(MTP_NAMES):
            return "mtp." + name
        return self.lm + name

    def part(self, name, i):
        h = self.h
        saved = h["experts"]
        h["experts"] = h["mtp_experts"]
        try:
            return super().part(name, i)
        finally:
            h["experts"] = saved


class Mtp(RefModel):
    def __init__(self, ckpt, norm="stream", combine="stream", pos="next", myllm=None):
        cfg_d = json.load(open(os.path.join(ckpt, "config.json")))
        tc = cfg_d.get("text_config", cfg_d)
        cfg = Config.from_dict(cfg_d)
        mtp_theta = (tc.get("mtp") or {}).get("rope_theta")
        if mtp_theta:
            cfg.rope_theta = mtp_theta
        super().__init__(cfg, MtpMyllmWeights(myllm) if myllm else MtpWeights(ckpt))
        self.norm, self.combine, self.pos = norm, combine, pos
        self.ls = LayerState()
        self.lm_head = None

    def reset(self):
        self.ls = LayerState()

    def hidden(self, hid, next_ids, pos0):
        """hid [T, 4H] (main hidden at t), next_ids [T] (token t+1) -> MTP output [T, H] before lm_head."""
        c, w = self.c, self.w
        H, S, eps = c.hidden_size, c.hc_count, c.rms_norm_eps
        T = hid.shape[0]
        hn = rms_norm(hid.astype(F32), w.get("pre_fc_norm_hidden.weight"), eps, group=H if self.norm == "stream" else None)
        en = rms_norm(w.rows("embed_tokens.weight", np.asarray(next_ids)).astype(F32), w.get("pre_fc_norm_embedding.weight"), eps)
        fe_name, fh_name = ("fc_hidden", "fc_embedding") if self.combine == "swap" else ("fc_embedding", "fc_hidden")
        fe = linear(en, w.get(f"{fe_name}.weight"))  # [T, H]
        fh_w = w.get(f"{fh_name}.weight")
        if self.combine in ("stream", "swap"):
            x = (linear(hn.reshape(T, S, H), fh_w) + fe[:, None, :]).reshape(T, S * H)
        else:  # "mean": one vector, copied to every stream like the main model's embedding
            x = np.tile(linear(hn.reshape(T, S, H).mean(1), fh_w) + fe, (1, S))
        a, inj = self.gated_residual("layers.0.attn_hyper_connection", x)
        a = self.attention(0, a, self.ls, pos0, rope_shift=1 if self.pos == "next" else 0)
        x = self.inject(x, a, inj)
        m, inj = self.gated_residual("layers.0.mlp_hyper_connection", x)
        x = self.inject(x, self.moe(0, m), inj)
        return self.gated_residual("hyper_connection_mixer", x, combine=False)

    def logits(self, y):
        if self.lm_head is None:
            self.lm_head = self.w.get("lm_head.weight")  # [V, H] f32, ~2 GB, kept
        return linear(y, self.lm_head)


def run(m: Mtp, hid, ids, top1, n, chunk=128):
    """Teacher forcing over positions t < n: returns (pred [n], agree_main, agree_text)."""
    m.reset()
    n = min(n, len(ids) - 2)
    pred = np.empty(n, np.int64)
    for t0 in range(0, n, chunk):
        T = min(chunk, n - t0)
        y = m.hidden(hid[t0 : t0 + T], ids[t0 + 1 : t0 + 1 + T], t0)
        pred[t0 : t0 + T] = m.logits(y).argmax(-1)
    main_next = top1[1 : n + 1]  # main model's greedy token at t+2 (its argmax at position t+1)
    text_next = np.asarray(ids[2 : n + 2])
    return pred, float((pred == main_next).mean()), float((pred == text_next).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--main", required=True)
    ap.add_argument("--texts", nargs="+", default=["en", "vi", "code"])
    ap.add_argument("--ids-dir", default="_data/ppl")
    ap.add_argument("--n", type=int, default=1 << 30)
    ap.add_argument("--variants", default="stream/stream/same")
    ap.add_argument("--myllm", help="take the MTP weights (and embed / lm_head) from this q4nx export")
    o = ap.parse_args()

    allv = [f"{a}/{b}/{c}" for a, b, c in itertools.product(["stream", "all"], ["stream", "mean"], ["next", "same"])]
    variants = allv if o.variants == "all" else o.variants.split(",")
    data = {}
    for name in o.texts:
        ids = [int(s) for s in open(os.path.join(o.ids_dir, name + ".ids")).read().split(",")]
        hid = np.load(os.path.join(o.main, name + ".hid.npy"), mmap_mode="r")
        top1 = np.load(os.path.join(o.main, name + ".top1.npy"))
        data[name] = (ids, hid, top1)
    lm_head = None
    for v in variants:
        norm, combine, pos = v.split("/")
        m = Mtp(o.checkpoint, norm, combine, pos, o.myllm)
        m.lm_head = lm_head
        t0 = time.time()
        res = []
        for name, (ids, hid, top1) in data.items():
            _, am, at = run(m, hid, ids, top1, o.n)
            res.append(f"{name}: main {am:.3f} text {at:.3f}")
        lm_head = m.lm_head
        print(f"{v:22} {'  '.join(res)}   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
