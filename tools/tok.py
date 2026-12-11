"""Encode / decode with the model's tokenizer.json (data only; no repo code).

  python tools/tok.py enc "text" [--tok PATH]     -> comma-separated ids
  python tools/tok.py dec 1,2,3 [--tok PATH]      -> text
"""
import argparse
import os
import sys

from tokenizers import Tokenizer

DEFAULT_TOK = os.environ.get("XE_TOK", "models/triskelor/qwen4-35b-a3b/tokenizer.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["enc", "dec"])
    ap.add_argument("arg")
    ap.add_argument("--tok", default=DEFAULT_TOK)
    o = ap.parse_args()
    t = Tokenizer.from_file(o.tok)
    if o.mode == "enc":
        print(",".join(str(i) for i in t.encode(o.arg).ids))
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(t.decode([int(x) for x in o.arg.split(",") if x]))
