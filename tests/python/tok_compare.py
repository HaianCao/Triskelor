"""tok_compare.py - the C++ tokenizer (tok_test) against the tokenizers library, token for token.

  python tests/python/tok_compare.py [--tok tokenizer.json] [--exe build/tok_test.exe]

Texts: paragraphs of local documents (Vietnamese, English, C++, Python, Markdown) and generated
stress strings (scripts, combining marks, emoji, digits, contractions, whitespace mixes, random
code points). Special-token strings are left out: the engine never parses them from text.
"""

import argparse
import glob
import os
import random
import subprocess
import tempfile

from tokenizers import Tokenizer

from tiktoken_ref import TiktokenRef

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def corpus():
    texts = []
    files = [os.path.join(ROOT, "README.md"), os.path.join(ROOT, "docs", "architecture.md")]
    files += sorted(glob.glob(os.path.join(ROOT, "src", "**", "*.cpp"), recursive=True))[:20]
    files += sorted(glob.glob(os.path.join(ROOT, "tools", "*.py")))[:10]
    for f in files:
        s = open(f, encoding="utf-8", errors="replace").read()
        texts.append(s)  # whole file
        texts += [p for p in s.split("\n\n") if p.strip()][:400]
    stress = [
        "Xin chào, bạn khỏe không?\n\n  x  y", "I'M HERE, it's fine, we'll see, they'RE, you'Ve", "don't'll'd",
        "日本語のテキストと中文混合，还有한국어도 있습니다。", "Ελληνικά και русский текст", "مرحبا بالعالم", "नमस्ते दुनिया",
        "e\u0301\u0302 a\u0300 combining ̀marks", "emoji 😀👍🏽 👨‍👩‍👧 🇻🇳", "123456789 3.14159 1,000,000 ٣٤٥ ²³",
        "tabs\tand\r\nwindows\r\n\r\nlines \u00a0nbsp\u2003em\u3000ideo", "   leading", "trailing   ", "\n\n\n", " ",
        "a\n \n b", "x \n", "  \t\n  \t", "!!!???...", " !!\n\n", "$€£¥₫", "user@example.com https://x.y/z?q=1&r=2",
        "def f(x):\n    return x**2  # comment\n", "int main() { return 0; }\r\n", "<tag attr=\"1\">", "'", "''s", "'S",
        "ǅungla ǈ", "Ａｂｃ１２３", "\u200b\u200c\u200dzero width", "\ufeffbom", "a" * 300, "ab " * 200,
    ]
    texts += stress
    rnd = random.Random(0)
    pools = [range(0x20, 0x7F), range(0xA0, 0x250), range(0x300, 0x370), range(0x400, 0x500), range(0x4E00, 0x4F00),
             range(0x1F600, 0x1F650), [0x20, 0x0A, 0x0D, 0x09, 0x3000, 0x2028, 0x85]]
    for _ in range(3000):
        n = rnd.randint(1, 40)
        texts.append("".join(chr(rnd.choice(rnd.choice(pools))) for _ in range(n)))
    return [t for t in texts if "\0" not in t and "<|" not in t and "<think>" not in t and "</think>" not in t
            and "<tool_" not in t and "</tool_" not in t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="models/triskelor/qwen4-35b-a3b/tokenizer.json")
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "tok_test.exe"))
    ap.add_argument("--tiktoken", default="models/Qwen4-35B-A3B/tiktoken.model",
                    help="the model's own tokenizer file (tiktoken BPE ranks); also compared")
    o = ap.parse_args()
    texts = corpus()
    tk = Tokenizer.from_file(o.tok)
    tt = TiktokenRef(o.tiktoken) if os.path.exists(o.tiktoken) else None
    if tt is None:
        print("no", o.tiktoken, "- tokenizers only")
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.bin"), os.path.join(d, "out.txt")
        open(inp, "wb").write("\0".join(texts).encode("utf-8"))
        r = subprocess.run([o.exe, o.tok, inp, out], capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip())
        if r.returncode != 0:
            return 1
        got = [[int(x) for x in line.split(",") if x] for line in open(out).read().split("\n")[: len(texts)]]
    bad = 0
    ntok = 0
    for t, g in zip(texts, got):
        ref = tk.encode(t, add_special_tokens=False).ids
        ntok += len(ref)
        if ref != g:
            bad += 1
            if bad <= 8:
                k = next((i for i in range(min(len(ref), len(g))) if ref[i] != g[i]), min(len(ref), len(g)))
                print(f"MISMATCH {t[:60]!r}: at {k}: ref {ref[k:k + 6]} {[tk.id_to_token(i) for i in ref[k:k + 6]]}"
                      f" got {g[k:k + 6]} {[tk.id_to_token(i) for i in g[k:k + 6]]}")
    print(f"tokenizers: {len(texts) - bad}/{len(texts)} texts identical ({ntok} tokens)")
    total_bad = bad
    if tt is not None:
        bad = 0
        for t, g in zip(texts, got):
            ref = tt.encode(t)
            if ref != g:
                bad += 1
                if bad <= 8:
                    k = next((i for i in range(min(len(ref), len(g))) if ref[i] != g[i]), min(len(ref), len(g)))
                    print(f"TIKTOKEN MISMATCH {t[:60]!r}: at {k}: ref {ref[k:k + 6]} got {g[k:k + 6]}")
        print(f"tiktoken.model: {len(texts) - bad}/{len(texts)} texts identical")
        total_bad += bad
    return 1 if total_bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
