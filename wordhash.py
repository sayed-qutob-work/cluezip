#!/usr/bin/env python3
"""wordhash-zip on real text: one model, one file, every hash size.

The file is split losslessly by textcodec into layer A (shapes: gaps, case,
punctuation), words, and layer C (layout). The receiver's model reads the
"view": layer A plus the words.

Pass 1, teacher-forced: the model reads the true view so far. For each
in-dictionary word it finds every candidate in the word's nmin-bit bucket
that scores above the true word ("beaters") and how many low hash bits each
shares with it. The true word's rank at any n >= nmin follows, so one pass
prices every n:
  * lossless when the sender also runs the model: n hash bits + the rank,
    coded by textcodec into a real stream with layers A and C and spellings;
  * how often the receiver's top pick is right on its own.
Pass 2, beam search: the hash-only receiver decodes the words from layer A
and the hashes alone (no corrections), for each n in --beam-ns.
Also: the model's cost for the exact file (LM at both ends), classic
compressors, and model-free receivers.

Usage:
  python -I wordhash.py --text data/canterbury/alice29.txt \
      --model HuggingFaceTB/SmolLM2-135M --beam-ns 10 \
      --out results/v1/alice29/SmolLM2-135M.json
"""
import argparse
import bz2
import json
import lzma
import math
import os
import sys
import time
import zlib
from collections import Counter

import pyppmd

# The default CUDA allocator keeps freed blocks of every size cached: a run
# held 3.4 GB for a 0.9 GB peak and starved the desktop. Expandable segments
# keep it at about 1.2 GB with identical results. Set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch                    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import textcodec as tc          # noqa: E402
from lm import LM, Batch, Ctx   # noqa: E402

LN2 = math.log(2)


def tz(x):
    """Low hash bits two words share: trailing zeros of the XOR."""
    return 63 if x == 0 else min(63, (x & -x).bit_length() - 1)


class Book:
    def __init__(self, path, dict_path, dict_size, nbytes=None, names=None):
        self.name = os.path.basename(path).split(".")[0]
        self.data = open(path, "rb").read()[:nbytes]
        self.doc = tc.split(self.data)
        self.base = tc.Dictionary(tc.load_words(dict_path, dict_size))
        self.names = tc.names_mode(names)
        self.A = tc.shapes(self.doc, self.base, names)
        self.pos = tc.word_positions(self.A)
        self.words = [self.doc.toks[i].lower() for i in self.pos]
        # oov: spelled out (and then added to the dictionary);
        # full: not hashed at all (spelled, or a name sent as its index).
        self.oov = [self.A[i][1].endswith("*") for i in self.pos]
        self.full = [self.A[i][1][-1] in "*!" for i in self.pos]

    def gap_case(self, i):
        gc, kind = self.A[i]
        gap = tc.view_piece(i, (gc, "l"), "")
        return gap, ("c" if kind[0] == "m" else kind[0])

    def follow_ids(self, lm, k):
        """Model tokens of the symbols after word k, up to the next word."""
        end = self.pos[k + 1] if k + 1 < len(self.pos) else len(self.A)
        return [x for j in range(self.pos[k] + 1, end) for x in lm.enc(tc.view_piece(j, self.A[j]))]

    def lead_ids(self, lm):
        end = self.pos[0] if self.pos else len(self.A)
        return [x for j in range(end) for x in lm.enc(tc.view_piece(j, self.A[j]))]


class Vocab:
    """The receiver's dictionary in model tokens, per (gap, case) rendering.
    Spelled-out words are appended, as textcodec does."""

    def __init__(self, lm, words):
        self.lm, self.words = lm, list(words)
        self.idx = {w: j for j, w in enumerate(self.words)}
        self.h = [tc.h64(w) for w in self.words]
        self.tabs, self.var = {}, {}

    def add(self, w):
        j = len(self.words)
        self.idx[w] = j
        self.words.append(w)
        self.h.append(tc.h64(w))
        for n, tab in self.tabs.items():
            tab.setdefault(self.h[j] & ((1 << n) - 1), []).append(j)

    def bucket(self, h, n):
        tab = self.tabs.get(n)
        if tab is None:
            tab = self.tabs[n] = {}
            for j, hj in enumerate(self.h):
                tab.setdefault(hj & ((1 << n) - 1), []).append(j)
        return tab.get(h & ((1 << n) - 1), [])

    def render(self, gap, case):
        v = self.var.setdefault((gap, case), [[], None])
        if len(v[0]) < len(self.words):
            v[0] += self.lm.enc_many([gap + tc.apply_case(w, case)
                                      for w in self.words[len(v[0]):]])
            v[1] = torch.tensor([s[0] for s in v[0]], device=self.lm.device)
        return v


# ------------------------------------------------------- pass 1: forced ----

def teacher_forced(lm, bk, nmin, log_every=2000):
    V = Vocab(lm, bk.base.words)
    ctx = Ctx(lm)
    sym_lp = sum(ctx.extend(bk.lead_ids(lm)))
    rows, t0 = [], time.time()
    for k, i in enumerate(bk.pos):
        w = bk.words[k]
        gap, case = bk.gap_case(i)
        wid = lm.enc(gap + tc.apply_case(w, case))
        fol = bk.follow_ids(lm, k)
        ctx.make_room(len(wid) + len(fol))
        lp0, pre = ctx.lp, ctx.clen
        lps = ctx.extend(wid + fol)
        s_true = sum(lps[:len(wid)])
        sym_lp += sum(lps[len(wid):])
        row = {"lp": round(s_true, 3)}
        if bk.full[k]:
            if bk.oov[k]:
                V.add(w)
            row["full"] = 1
        else:
            jt = V.idx[w]
            ht = V.h[jt]
            cand = [j for j in V.bucket(ht, nmin) if j != jt]
            seqs_all, first_all = V.render(gap, case)
            first = first_all[torch.tensor(cand, device=lm.device, dtype=torch.long)]
            beat = lm.beaters(ctx, lp0, first, [seqs_all[j] for j in cand], s_true, upto=pre)
            hist = Counter(tz(V.h[cand[x]] ^ ht) for x in beat)
            if hist:
                row["b"] = sorted(hist.items())
        rows.append(row)
        if (k + 1) % log_every == 0:
            r1 = sum(1 for r in rows if "full" not in r and "b" not in r) / len(rows)
            print(f"  forced {k + 1}/{len(bk.pos)} words, {time.time() - t0:.0f}s, "
                  f"top-1 at {nmin} bits {r1:.1%}", flush=True)
    return rows, sym_lp, time.time() - t0


def rank_at(row, n):
    """1-based rank of the true word in its n-bit bucket."""
    return 1 + sum(c for t, c in row.get("b", ()) if t >= n)


# ---------------------------------------------------------- pass 2: beam ----

def beam_decode(lm, bk, n, beam, limit=None, log_every=2000):
    """Hash-only receiver: beam search over each word's n-bit bucket, with
    layer A known. All beams share one batched cache (lm.Batch)."""
    V = Vocab(lm, bk.base.words)
    st = Batch(lm, bk.lead_ids(lm))
    scores, hist = [0.0], [None]
    K = len(bk.pos) if limit is None else min(limit, len(bk.pos))
    t0 = time.time()
    for k in range(K):
        i = bk.pos[k]
        gap, case = bk.gap_case(i)
        fol = bk.follow_ids(lm, k)
        if bk.full[k]:                         # sent in full: every beam has it
            w = bk.words[k]
            if bk.oov[k]:
                V.add(w)
            ids = lm.enc(gap + tc.apply_case(w, case)) + fol
            scores = [s + t for s, t in zip(scores, st.extend([ids] * len(scores)))]
            hist = [(V.idx[w], h) for h in hist]
            continue
        cand = V.bucket(V.h[V.idx[bk.words[k]]], n)   # the n bits the sender sent
        seqs_all, first_all = V.render(gap, case)
        seqs = [seqs_all[j] for j in cand]
        first = first_all[torch.tensor(cand, device=lm.device, dtype=torch.long)]
        pool = st.topk(scores, first, seqs, beam)
        st.select([r for _, r, _ in pool])
        tot = st.extend([seqs[x] + fol for _, _, x in pool])
        scores = [scores[r] + t for (_, r, _), t in zip(pool, tot)]
        hist = [(cand[x], hist[r]) for _, r, x in pool]
        if (k + 1) % log_every == 0:
            print(f"  beam n={n} {k + 1}/{K} words, {time.time() - t0:.0f}s", flush=True)
    out, h = [], hist[max(range(len(scores)), key=lambda r: scores[r])]
    while h is not None:
        out.append(V.words[h[0]])
        h = h[1]
    return out[::-1], time.time() - t0


# ------------------------------------------------------------ baselines ----

@torch.no_grad()
def lm_exact_bits(lm, data):
    """LM at both ends: the model's code length for the exact file
    (CRLF folded to LF plus a 1-bit flag, as textcodec does)."""
    doc = tc.split(data)
    text = data.decode("latin-1")
    if doc.crlf:
        text = text.replace("\r\n", "\n")
    lm.tok.model_max_length = 10 ** 9
    ids = lm.tok.encode(text, add_special_tokens=False)
    keep, step, total = lm.ctx_keep, lm.ctx_max - lm.ctx_keep - 1, 0.0
    for start in range(0, len(ids), step):
        ctx_ids = ids[max(0, start - keep):start]
        win = [lm.bos] + ctx_ids + ids[start:start + step]
        logits = lm.model(input_ids=torch.tensor([win], device=lm.device)).logits[0]
        tgt = torch.tensor(win[1:], device=lm.device)
        for s0 in range(len(ctx_ids), len(tgt), 128):     # slices keep memory low
            lp = torch.log_softmax(logits[s0:min(s0 + 128, len(tgt))].float(), -1)
            total -= lp.gather(1, tgt[s0:s0 + len(lp)].unsqueeze(1)).sum().item()
        del logits
    return total / LN2 + 1, len(ids)


def classic_bits(data):
    out = {
        "gzip -9": 8 * len(zlib.compress(data, 9)),
        "bzip2 -9": 8 * len(bz2.compress(data, 9)),
        "xz -9e": 8 * len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)),
    }
    best = min((8 * len(pyppmd.compress(data, max_order=o, mem_size=256 << 20)), o)
               for o in (4, 6, 8, 10, 12, 16))
    out[f"PPMd var.I (best order, {best[1]})"] = best[0]
    return out


def side_costs(bk):
    """Layer sizes from a real round trip with the model-free index coder."""
    blob, cost, _, _ = tc.encode(bk.data, bk.base, tc.plain_coder, bk.names)
    assert tc.decode(blob, bk.base, tc.plain_coder, bk.names) == bk.data, "round trip failed"
    return 8 * len(blob), {k: round(v) for k, v in cost.items()}


# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--dict", default="data/en_50k.txt")
    ap.add_argument("--dict-size", type=int, default=50000)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--nmin", type=int, default=4)
    ap.add_argument("--nmax", type=int, default=16)
    ap.add_argument("--beam-ns", default="10")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--beam-words", type=int, default=None)
    ap.add_argument("--ctx-keep", type=int, default=512)
    ap.add_argument("--ctx-max", type=int, default=1024)
    ap.add_argument("--bytes", type=int, default=None, help="use only the first N bytes")
    ap.add_argument("--no-forced", action="store_true")
    ap.add_argument("--names", nargs="?", const="first", choices=["first", "all"], default=None,
                    help="send names in full: their first appearance (the default), or every "
                         "appearance (see textcodec.shapes)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget-mb", type=int, default=None,
                    help="GPU memory for one batch of candidate scoring (default: 40%% of free, up to 1.2 GB)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    bk = Book(a.text, a.dict, a.dict_size, a.bytes, a.names)
    nw, noov, nfull = len(bk.words), sum(bk.oov), sum(bk.full)
    print(f"{bk.name}: {len(bk.data):,} B, {len(bk.A):,} tokens, {nw:,} words "
          f"({noov} spelled out, {nfull - noov} names sent in full), model {a.model}", flush=True)
    lm = LM(a.model, device=a.device, ctx_keep=a.ctx_keep, ctx_max=a.ctx_max,
            budget=a.budget_mb and a.budget_mb * 1e6)
    res = {"text": a.text, "name": bk.name, "bytes": len(bk.data), "tokens": len(bk.A),
           "words": nw, "spelled": noov, "names": bk.names, "sent_full": nfull,
           "dict": len(bk.base.words),
           "model": a.model, "params": lm.params, "ctx": [lm.ctx_keep, lm.ctx_max],
           "nmin": a.nmin, "classic_bits": classic_bits(bk.data)}

    t0 = time.time()
    res["lm_exact_bits"], res["lm_exact_tokens"] = lm_exact_bits(lm, bk.data)
    res["lm_exact_seconds"] = round(time.time() - t0, 1)
    print(f"  LM at both ends: {res['lm_exact_bits'] / 8:,.0f} B "
          f"({res['lm_exact_bits'] / len(bk.data):.3f} bits/byte), {res['lm_exact_seconds']}s",
          flush=True)

    plain_bits, plain_cost = side_costs(bk)
    res["side_bits"] = {k: v for k, v in plain_cost.items() if k != "word"}
    res["no_model"] = {"dictionary index": plain_bits, "frequency order": {}}

    ns = list(range(a.nmin, a.nmax + 1))
    if not a.no_forced:
        rows, sym_lp, secs = teacher_forced(lm, bk, a.nmin)
        res["forced_seconds"] = round(secs, 1)
        res["lm_word_bits"] = round(-sum(r["lp"] for r in rows) / LN2)
        res["lm_symbol_bits"] = round(-sym_lp / LN2)
        hashed = nw - nfull
        res["per_n"] = {}
        for n in ns:
            top1 = sum(1 for r in rows if "full" not in r and rank_at(r, n) == 1)
            coder = tc.HashCoder(n, lambda k, i, w, cands, n=n: rank_at(rows[k], n) - 1)
            bits, cost, _, _ = tc.encode(bk.data, bk.base, coder, bk.names)
            fbits, _, _, _ = tc.encode(bk.data, bk.base,
                                       tc.HashCoder(n, tc.freq_rank, tc.freq_pick), bk.names)
            res["no_model"]["frequency order"][n] = 8 * len(fbits)
            res["per_n"][n] = {"top1": top1 / hashed, "lossless_bits": 8 * len(bits),
                               "hash_bits": round(cost["hash"]), "rank_bits": round(cost["rank"])}
        res["rows"] = rows
        print("  lossless (sender runs the model): " + ", ".join(
            f"{n}: {res['per_n'][n]['lossless_bits'] / 8:,.0f} B" for n in ns), flush=True)
        print("  top-1: " + ", ".join(f"{n}: {res['per_n'][n]['top1']:.1%}" for n in ns), flush=True)

    res["beam"] = {}
    for n in [int(x) for x in a.beam_ns.split(",") if x]:
        dec, secs = beam_decode(lm, bk, n, a.beam, a.beam_words)
        K = len(dec)
        pairs = [(d, t) for d, t, f in zip(dec, bk.words, bk.full) if not f]
        ok = sum(d == t for d, t in pairs)
        errs = Counter(f"{t}->{d}" for d, t in pairs if d != t)
        wrong = [[k, d] for k, (d, t) in enumerate(zip(dec, bk.words)) if d != t]
        side = sum(res["side_bits"].values())
        res["beam"][n] = {
            "words": K, "beam": a.beam, "hashed": len(pairs), "right": ok,
            "accuracy": ok / max(1, len(pairs)), "seconds": round(secs, 1),
            "size_bits": side + n * sum(1 for f in bk.full[:K] if not f) if K == nw else None,
            "top_errors": errs.most_common(40),
            "errors_at": wrong,
            "sample": " ".join(d if d == t else f"[{d}|{t}]" for d, t in zip(dec[:200], bk.words)),
        }
        print(f"  beam n={n}: {ok}/{len(pairs)} = {ok / max(1, len(pairs)):.2%} right, {secs:.0f}s; "
              f"top errors {errs.most_common(8)}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
