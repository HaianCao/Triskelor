r"""chat_template_check.py - the tokens of a triskelor --chat session against the model's chat
encoding (the rules of encoding_qwen4.py, re-implemented here: that file is not run).

  set XE_CHAT_DUMP=dump.txt & triskelor ... --chat ...      (the dump is rewritten every turn)
  python tests/python/chat_template_check.py dump.txt

Rendering (Qwen4ChatEncoding.encode with add_generation_prompt=True, preserve_thinking=True):
system "Reasoning effort is set to X." first, then the messages; each segment tokenized on its own,
control tokens only in scaffolding; assistant turns as <think>strip(reasoning)</think>strip(content)
<|im_end|>\n; generation prompt <|im_start|>assistant\n<think>, plus </think> for effort off.
"""

import argparse
import os
import sys

import regex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiktoken_ref import TiktokenRef  # noqa: E402

SPECIAL = {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046, "<think>": 248068,
           "</think>": 248069}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--tiktoken", default="models/Qwen4-35B-A3B/tiktoken.model")
    o = ap.parse_args()
    tok = TiktokenRef(o.tiktoken)
    lines = open(o.dump, encoding="ascii").read().split("\n")
    got = [int(x) for x in lines[0][4:].split(",") if x]
    msgs = []
    for ln in lines[1:]:
        if ln:
            k, _, h = ln.partition(" ")
            msgs.append((k, bytes.fromhex(h)))
    spec_re = regex.compile("|".join(regex.escape(s) for s in SPECIAL))

    ids = []

    def sp(text):  # scaffolding: allowed_special="all"
        pos = 0
        for m in spec_re.finditer(text):
            ids.extend(tok.encode(text[pos:m.start()]))
            ids.append(SPECIAL[m.group()])
            pos = m.end()
        ids.extend(tok.encode(text[pos:]))

    def dt(text):  # data: no special tokens
        if text:
            ids.extend(tok.encode(text))

    effort = msgs[0][1].decode()
    assert msgs[0][0] == "effort"
    for k, v in [("sys", f"Reasoning effort is set to {effort}.".encode())] + msgs[1:]:
        if k in ("sys", "user"):
            sp(f"<|im_start|>{'system' if k == 'sys' else 'user'}\n")
            dt(v.decode("utf-8", errors="replace"))
            sp("<|im_end|>\n")
        elif k == "asst":
            r, c = v.split(b"\x01", 1)
            sp("<|im_start|>assistant\n")
            sp("<think>")
            dt(r.decode("utf-8", errors="replace").strip())
            sp("</think>")
            dt(c.decode("utf-8", errors="replace").strip())
            sp("<|im_end|>")
            sp("\n")
    sp("<|im_start|>assistant\n")
    sp("<think>")
    if effort == "off":
        sp("</think>")
    if ids == got:
        print(f"identical: {len(ids)} tokens, {len(msgs) - 1} messages")
        return 0
    k = next((i for i in range(min(len(ids), len(got))) if ids[i] != got[i]), min(len(ids), len(got)))
    print(f"DIFFERENT at token {k} of {len(ids)} (engine {len(got)}): reference {ids[k:k + 8]} engine {got[k:k + 8]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
