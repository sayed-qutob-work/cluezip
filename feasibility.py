#!/usr/bin/env python3
"""wordhash-zip feasibility check.

The sender sends each word as the low n bits of its SHA-256 hash. The receiver
keeps a dictionary, so every hash names a bucket of candidate words, and a
language model picks the likeliest candidate given the text so far.

Two measurements per model:
  * teacher-forced: with the true text so far, how often is the true word the
    model's top pick in its bucket? This gives a lossless size for a sender
    that also runs the model and sends corrections where the receiver would
    guess wrong.
  * beam search: the receiver decodes from hashes alone (a sender with no
    model), so mistakes can snowball. This gives the lossy word accuracy.

Usage:
  python -I feasibility.py --text data/canterbury/alice29.txt \
      --dict data/en_50k.txt --model openai-community/gpt2 --out results/gpt2.json
"""
import argparse
import bz2
import copy
import hashlib
import json
import lzma
import math
import re
import time
import zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CLITICS = ("'s", "'t", "'m", "'re", "'ll", "'ve", "'d")
PUNCT = (".", ",", ";", ":", "!", "?", "-")
ATTACH = set(CLITICS) | set(PUNCT)
TOKEN_RE = re.compile(r"[a-z]+|(?<=[a-z])'(?:s|t|m|re|ll|ve|d)(?![a-z])|[.,;:!?-]")
DICT_RE = re.compile(r"[a-z]+|'(?:s|t|m|re|ll|ve|d)")


# ---------------------------------------------------------------- text ----

def load_tokens(path, limit):
    raw = open(path, encoding="latin-1").read().replace("\r\n", "\n")
    start = raw.find("CHAPTER I")
    if start >= 0:
        raw = raw[start:]
    toks = TOKEN_RE.findall(raw.lower())
    return toks[:limit] if limit else toks


def render(tok, prev):
    """How a token appears in running text: words get a leading space,
    punctuation and clitics attach to the previous token."""
    if tok in ATTACH or prev == "-":
        return tok
    return " " + tok


def detok(toks):
    out, prev = [], None
    for t in toks:
        out.append(render(t, prev))
        prev = t
    return "".join(out).lstrip()


def load_dict(path, size):
    words, freq = [], {}
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) != 2:
            continue
        w, c = parts[0].lower(), int(parts[1])
        if not DICT_RE.fullmatch(w) or w in freq:
            continue
        words.append(w)
        freq[w] = c
        if len(words) >= size:
            break
    # The subtitle list has no punctuation: give it common-word counts so the
    # frequency-only baseline still picks it sometimes.
    top = max(freq.values())
    for i, p in enumerate(PUNCT):
        freq[p] = top // (2 + i)
        words.append(p)
    return words, freq


def h64(tok):
    return int.from_bytes(hashlib.sha256(tok.encode()).digest()[:8], "little")


def gamma_bits(x):
    """Length of the Elias gamma code for an integer x >= 1."""
    return 2 * int(math.log2(x)) + 1


# --------------------------------------------------------------- model ----

class Scorer:
    def __init__(self, name, ctx, device):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16).to(device).eval()
        self.start = self.tok.eos_token_id
        self.ctx = ctx
        self.device = device
        self._enc = {}
        self.params = sum(p.numel() for p in self.model.parameters())

    def enc(self, s):
        ids = self._enc.get(s)
        if ids is None:
            ids = self.tok.encode(s, add_special_tokens=False)
            self._enc[s] = ids
        return ids

    @torch.no_grad()
    def score(self, prefix_ids, strs, chunk=96):
        """Natural-log probability of each string following the prefix."""
        ctx = [self.start] + prefix_ids[-self.ctx:]
        ids = [self.enc(s) for s in strs]
        out = self.model(input_ids=torch.tensor([ctx], device=self.device),
                         use_cache=True)
        lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
        scores = lp0[torch.tensor([x[0] for x in ids], device=self.device)].clone()
        multi = [j for j, x in enumerate(ids) if len(x) > 1]
        for c0 in range(0, len(multi), chunk):
            sel = multi[c0:c0 + chunk]
            m1 = max(len(ids[j]) for j in sel) - 1
            inp, tgt, mask = [], [], []
            for j in sel:
                x = ids[j]
                pad = m1 - (len(x) - 1)
                inp.append(x[:-1] + [self.start] * pad)
                tgt.append(x[1:] + [self.start] * pad)
                mask.append([1.0] * (len(x) - 1) + [0.0] * pad)
            pkv = copy.deepcopy(out.past_key_values)
            pkv.batch_repeat_interleave(len(sel))
            o2 = self.model(input_ids=torch.tensor(inp, device=self.device),
                            past_key_values=pkv, use_cache=True)
            logits = o2.logits.float()
            tgt_t = torch.tensor(tgt, device=self.device)
            picked = logits.gather(2, tgt_t.unsqueeze(-1)).squeeze(-1)
            lp = (picked - torch.logsumexp(logits, -1)) * torch.tensor(
                mask, device=self.device)
            scores[torch.tensor(sel, device=self.device)] += lp.sum(1)
        return scores


# ----------------------------------------------------------- experiments ----

def teacher_forced(scorer, toks, vocab, freq, hashes, nmin, ns):
    buckets = {}
    for w in vocab:
        buckets.setdefault(hashes[w] & ((1 << nmin) - 1), []).append(w)
    rows, prefix = [], []
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else None
        ht = hashes.get(t, h64(t))
        cands = list(buckets.get(ht & ((1 << nmin) - 1), []))
        oov = t not in vocab
        if oov:
            cands.append(t)          # scored only for the arithmetic-coding cost
        s = scorer.score(prefix, [render(c, prev) for c in cands]).tolist()
        ti = cands.index(t)
        true_lp = s[ti]
        row = {"tok": t, "oov": oov, "lp": true_lp, "lm_rank": {}, "uni_rank": {}}
        for n in ns:
            if oov:
                continue
            mask = (1 << n) - 1
            same = [j for j, c in enumerate(cands)
                    if c in vocab and (hashes[c] & mask) == (ht & mask)]
            row["lm_rank"][n] = 1 + sum(1 for j in same if s[j] > true_lp)
            row["uni_rank"][n] = 1 + sum(1 for j in same if freq[cands[j]] > freq[t])
        rows.append(row)
        prefix += scorer.enc(render(t, prev))
        if (i + 1) % 500 == 0:
            print(f"  teacher-forced {i + 1}/{len(toks)}", flush=True)
    return rows


def lossless_bits(rows, n, key):
    """n hash bits per token, plus a correction list (Elias gamma gap + code)
    wherever the receiver's top pick is wrong. OOV words are spelled out."""
    N = len(rows)
    bits = n * N + gamma_bits(N) + 64          # length + rough header
    errors, last = 0, -1
    for i, r in enumerate(rows):
        if r["oov"]:
            code = 1
            extra = gamma_bits(len(r["tok"])) + 5 * len(r["tok"])
        elif r[key][n] > 1:
            code = r[key][n]                     # >= 2
            extra = 0
        else:
            continue
        errors += 1
        bits += gamma_bits(i - last) + gamma_bits(code) + extra
        last = i
    bits += gamma_bits(errors + 1)
    return bits, errors


def beam_decode(scorer, toks, vocab, hashes, n, beam):
    mask = (1 << n) - 1
    buckets = {}
    for w in vocab:
        buckets.setdefault(hashes[w] & mask, []).append(w)
    beams = [(0.0, [], [])]
    for i, t in enumerate(toks):
        cands = buckets.get(hashes.get(t, h64(t)) & mask) or ["<?>"]
        new = []
        for sc, words, ids in beams:
            prev = words[-1] if words else None
            strs = [render(c, prev) for c in cands]
            s = scorer.score(ids, strs)
            top = torch.topk(s, min(beam, len(cands)))
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                new.append((sc + v, words + [cands[j]],
                            (ids + scorer.enc(strs[j]))[-scorer.ctx:]))
        new.sort(key=lambda b: -b[0])
        beams = new[:beam]
    return beams[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument("--dict-size", type=int, default=50000)
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--beam-tokens", type=int, default=1000)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--beam-ns", default="10,12")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--nmin", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    toks = load_tokens(a.text, a.tokens)
    words, freq = load_dict(a.dict, a.dict_size)
    vocab = set(words)
    hashes = {w: h64(w) for w in words}
    text = detok(toks).encode()
    ns = list(range(a.nmin, 17))

    print(f"{a.model}: {len(toks)} tokens, {len(text)} bytes, "
          f"dictionary {len(vocab)}, OOV {sum(t not in vocab for t in toks)}",
          flush=True)
    scorer = Scorer(a.model, a.ctx, "cuda")
    t0 = time.time()
    rows = teacher_forced(scorer, toks, vocab, freq, hashes, a.nmin, ns)
    tf_secs = time.time() - t0

    res = {
        "model": a.model, "params": scorer.params, "tokens": len(toks),
        "bytes": len(text), "dict": len(vocab),
        "oov": sum(r["oov"] for r in rows), "tf_seconds": round(tf_secs, 1),
        "baselines_bits": {
            "raw": 8 * len(text),
            "gzip-9": 8 * len(zlib.compress(text, 9)),
            "bzip2-9": 8 * len(bz2.compress(text, 9)),
            "xz-9e": 8 * len(lzma.compress(text, preset=9 | lzma.PRESET_EXTREME)),
        },
        "lm_arith_bits": round(-sum(r["lp"] for r in rows) / math.log(2)),
        "per_n": {},
    }
    for n in ns:
        inv = [r for r in rows if not r["oov"]]
        lm_bits, lm_err = lossless_bits(rows, n, "lm_rank")
        uni_bits, uni_err = lossless_bits(rows, n, "uni_rank")
        res["per_n"][n] = {
            "lm_top1": sum(r["lm_rank"][n] == 1 for r in inv) / len(rows),
            "uni_top1": sum(r["uni_rank"][n] == 1 for r in inv) / len(rows),
            "lm_lossless_bits": lm_bits, "lm_errors": lm_err,
            "uni_lossless_bits": uni_bits, "uni_errors": uni_err,
        }

    res["beam"] = {}
    bt = toks[:a.beam_tokens]
    for n in [int(x) for x in a.beam_ns.split(",")]:
        t0 = time.time()
        dec = beam_decode(scorer, bt, vocab, hashes, n, a.beam)
        ok = sum(d == t for d, t in zip(dec, bt))
        res["beam"][n] = {"tokens": len(bt), "beam": a.beam,
                          "accuracy": ok / len(bt),
                          "seconds": round(time.time() - t0, 1),
                          "sample": " ".join(d if d == t else f"[{d}|{t}]"
                                             for d, t in zip(dec[:150], bt))}
        print(f"  beam n={n}: {ok}/{len(bt)} right", flush=True)

    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "beam"}, indent=1))
    for n, b in res["beam"].items():
        print(f"beam n={n} acc={b['accuracy']:.3f} ({b['seconds']}s)\n{b['sample']}\n")


if __name__ == "__main__":
    main()
