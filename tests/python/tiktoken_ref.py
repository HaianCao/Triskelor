"""tiktoken_ref.py - the Qwen4 reference tokenizer (tiktoken.model + the pattern of the model's
tokenization_qwen4.py) re-implemented: tiktoken's byte-pair merge by rank, without the tiktoken
package. Text is data: special-token strings are not recognized (disallowed_special=()).
"""

import base64

import regex

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")


class TiktokenRef:
    def __init__(self, path):
        self.ranks = {}
        for line in open(path, "rb"):
            if line.strip():
                tok, rank = line.split()
                self.ranks[base64.b64decode(tok)] = int(rank)
        self.pat = regex.compile(PAT)
        self.cache = {}

    def _bpe(self, piece):
        r = self.ranks.get(piece)
        if r is not None:
            return [r]
        # tiktoken _byte_pair_merge: merge the adjacent pair of lowest rank (leftmost on ties)
        parts = list(range(len(piece) + 1))
        big = 1 << 62

        def rank(i):
            if i + 2 < len(parts):
                return self.ranks.get(piece[parts[i]:parts[i + 2]], big)
            return big

        rs = [rank(i) for i in range(len(parts) - 1)]
        while len(parts) > 2:
            m = min(rs[:-1]) if len(rs) > 1 else big
            if m == big:
                break
            i = rs.index(m)
            del parts[i + 1]
            del rs[i + 1]
            rs[i] = rank(i)
            if i > 0:
                rs[i - 1] = rank(i - 1)
        return [self.ranks[piece[parts[i]:parts[i + 1]]] for i in range(len(parts) - 1)]

    def encode(self, text):
        out = []
        for m in self.pat.finditer(text):
            p = m.group().encode("utf-8")
            ids = self.cache.get(p)
            if ids is None:
                ids = self.cache[p] = self._bpe(p)
            out += ids
        return out
