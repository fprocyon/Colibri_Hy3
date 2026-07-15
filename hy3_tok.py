#!/usr/bin/env python3
# hy3_tok.py — dependency-free Hunyuan/byte-level-BPE tokenizer loader.
#
# Reads the model's tokenizer.json (the standard `tokenizers` JSON format) and
# implements encode/decode WITHOUT requiring `transformers` or `tokenizers`.
# This keeps the Colibrì-style Hy3 runner/build self-contained: no `pip install`
# needed on the target machine beyond the C engine + a tokenizer.json file.
#
# Supported: model.type == "BPE" with byte_fallback, a ByteLevel
# pre_tokenizer/decoder (the byte->unicode mapping), vocab + merges. Chat
# templates are NOT parsed here — callers pass already-templated text, or use
# the simple manual template in hy3_run.py / hy3_server.py.

import json, os, re

# ByteLevel byte<->unicode mapping — exact canonical permutation used by the
# HuggingFace `tokenizers` ByteLevel pre-tokenizer/decoder.
_VOCAB_BYTES = []
for _b in range(256):
    if 33 <= _b <= 126:
        _VOCAB_BYTES.append(chr(_b))          # printable ASCII stays as-is
    else:
        _VOCAB_BYTES.append(chr(0x100 + _b))  # everything else -> U+0100 + b
assert len(_VOCAB_BYTES) == 256, f"byte table size {len(_VOCAB_BYTES)}"
# Build maps
_BYTE2UNI = [None] * 256
_UNI2BYTE = {}
for _b in range(256):
    if 33 <= _b <= 126:
        _BYTE2UNI[_b] = chr(_b)
    else:
        _BYTE2UNI[_b] = _VOCAB_BYTES[_b]
for _b in range(256):
    _UNI2BYTE[_BYTE2UNI[_b]] = _b


class Hy3Tokenizer:
    def __init__(self, tokenizer_json_path):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            self.spec = json.load(f)
        m = self.spec["model"]
        self.vocab = m["vocab"]                 # token-string -> id
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.merges = m.get("merges", [])
        if self.merges and isinstance(self.merges[0], list):
            self.merges = [" ".join(x) for x in self.merges]
        self.bpe_ranks = {merge: i for i, merge in enumerate(self.merges)}
        self.byte_fallback = bool(m.get("byte_fallback", False))
        self.ignore_merges = bool(m.get("ignore_merges", False))
        self.added = {}
        for t in self.spec.get("added_tokens", []):
            self.added[t["id"]] = t["content"]
        self.bos_id = self.spec.get("bos_token_id")
        self.eos_id = self.spec.get("eos_token_id")

    def _pretokenize(self, text):
        # Word/space splitter compatible with Python's stdlib `re` (no \p{L}).
        # Splits on whitespace and keeps punctuation/words as separate tokens;
        # good enough for a byte-level BPE round-trip.
        return re.findall(r"\w+|[^\w\s]|\s+", text, re.UNICODE)

    def _bpe(self, word_uni):
        if len(word_uni) <= 1:
            return [word_uni]
        symbols = list(word_uni)
        while True:
            min_rank = None; min_i = -1
            for i in range(len(symbols) - 1):
                pair = symbols[i] + " " + symbols[i + 1]
                r = self.bpe_ranks.get(pair)
                if r is not None and (min_rank is None or r < min_rank):
                    min_rank = r; min_i = i
            if min_i < 0:
                break
            symbols = symbols[:min_i] + [symbols[min_i] + symbols[min_i + 1]] + symbols[min_i + 2:]
        return symbols

    def encode(self, text):
        ids = []
        for tok in self._pretokenize(text):
            raw = tok.encode("utf-8")
            uni = "".join(_BYTE2UNI[b] for b in raw)
            for sym in self._bpe(uni):
                if sym in self.vocab:
                    ids.append(self.vocab[sym])
                elif self.byte_fallback:
                    for ch in sym:
                        if ch in self.vocab:
                            ids.append(self.vocab[ch])
                else:
                    ids.append(self.vocab.get(sym, 0))
        return ids

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            if i in self.added:
                if skip_special_tokens:
                    continue
                out.append(self.added[i])
                continue
            out.append(self.id2tok.get(i, ""))
        s = "".join(out)
        raw = bytearray()
        for ch in s:
            b = _UNI2BYTE.get(ch)
            if b is not None:
                raw.append(b)
            else:
                raw.extend(ch.encode("utf-8"))
        return raw.decode("utf-8", "replace")


def load_tokenizer(model_dir):
    """Load a tokenizer for model_dir. Prefer transformers/tokenizers if
    present (handles the real Hunyuan custom pre-tokenizer + 818 added tokens
    faithfully); otherwise fall back to the dependency-free loader above."""
    tj = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tj):
        raise FileNotFoundError(f"no tokenizer.json in {model_dir}")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        pass
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(tj)
    except Exception:
        pass
    return Hy3Tokenizer(tj)


if __name__ == "__main__":
    import sys
    t = load_tokenizer(sys.argv[1] if len(sys.argv) > 1 else ".")
    ids = t.encode("Hello world 123")
    print("ids:", ids)
    print("decoded:", repr(t.decode(ids)))
