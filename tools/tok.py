"""Encode / decode with the checkpoint's tokenizer-compat/tokenizer.json (data only; no repo code).

  python tok.py enc "text"            -> comma-separated ids
  python tok.py dec 1,2,3             -> text
"""
import sys
from tokenizers import Tokenizer

TOK = "models/Qwen4-35B-A3B.q45.myllm/tokenizer.json"

if __name__ == "__main__":
    t = Tokenizer.from_file(TOK)
    mode, arg = sys.argv[1], sys.argv[2]
    if mode == "enc":
        print(",".join(str(i) for i in t.encode(arg).ids))
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(t.decode([int(x) for x in arg.split(",") if x]))
