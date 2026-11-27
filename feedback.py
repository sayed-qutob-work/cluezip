"""Step 2: the feedback protocol, simulated on a whole file.

The sender has no model. It sends the hash-only stream (layer A, n hash
bits per word, layer C). The receiver decodes a block of B words with beam
search and sends back a t-bit check tag of its best row; the sender answers
with 1 bit: right (ACK) or not (NAK). On a NAK the receiver sends back the
positions of the q words it is least sure of (smallest gap to the runner-up
from the same parent), and the sender answers each with one more bit of
that word's hash, which halves its bucket (the sender has the dictionary,
so this needs no model). The receiver decodes the block again with the
smaller buckets; a bucket of one word is known. Each round asks for twice
as many words as the last (picked again from the new decode, so a word can
be asked again), until the tag matches.

The sender's answers come from the true text; nothing else of the truth is
used. Bits are ideal code lengths (forward: hash, answers, 1 bit per check;
backward: tags and positions). A false tag match would leave a wrong word in
the output; it is counted, and with a 24-bit tag it should not happen.

    python -I feedback.py --text data/canterbury/alice29.txt \\
        --model HuggingFaceTB/SmolLM2-135M --ns 8,10 --names all \\
        --out results/v2/alice29/SmolLM2-135M.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# The default CUDA allocator keeps freed blocks of every size cached: a run
# held 3.4 GB for a 0.9 GB peak and starved the desktop. Expandable segments
# keep it at about 1.2 GB with identical results. Set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch                                   # noqa: E402

import textcodec as tc                         # noqa: E402
from lm import LM, Batch                       # noqa: E402
from wordhash import Book, Vocab, side_costs, classic_bits   # noqa: E402


def block_tag(words, t):
    return int.from_bytes(hashlib.sha256(" ".join(words).encode()).digest()[:8], "big") & ((1 << t) - 1)


def log2_choose(m, q):
    return (math.lgamma(m + 1) - math.lgamma(q + 1) - math.lgamma(m - q + 1)) / math.log(2)


class Receiver:
    def __init__(self, lm, bk, n, beam):
        self.lm, self.bk, self.n, self.beam = lm, bk, n, beam
        self.V = Vocab(lm, bk.base.words)

    def known(self, k):
        """Add a spelled-out word to the vocabulary the first time it comes."""
        w = self.bk.words[k]
        if self.bk.oov[k] and w not in self.V.idx:
            self.V.add(w)
        return w

    def cand(self, k, extra):
        """Word k's bucket: its n hash bits plus `extra` more from answers."""
        V, n = self.V, self.n
        h = V.h[V.idx[self.bk.words[k]]]
        c = V.bucket(h, n)
        if extra:
            mask = (1 << (n + extra)) - 1
            c = [j for j in c if not (V.h[j] ^ h) & mask]
        return c

    @torch.no_grad()
    def decode(self, st, ks, extra, excl=None, fixed=None):
        """Beam search over words ks from the single context in st; extra[k]
        is how many answer bits word k has, excl[k] the vocabulary indices
        it is known not to be, fixed[k] the index it is known to be. Returns
        the final rows as [(score, words, margins)], best first, and st.
        margins[j] is, along that row's path, how far (nats) word j beat the
        best other candidate from the same parent (None: word was known)."""
        bk, lm, V = self.bk, self.lm, self.V
        scores, hist, steps = [0.0], [None], []
        t0, log = time.time(), len(ks) > 5000
        for k in ks:
            if log and k and k % 2000 == 0:
                print(f"  n={self.n} {k:,}/{len(ks):,} words, {time.time() - t0:.0f}s", flush=True)
            i = bk.pos[k]
            gap, case = bk.gap_case(i)
            fol = bk.follow_ids(lm, k)
            if bk.full[k]:
                cand = None
            elif fixed and k in fixed:
                cand = [fixed[k]]
            else:
                cand = self.cand(k, extra.get(k, 0))
                if excl and k in excl:
                    cand = [j for j in cand if j not in excl[k]]
            if cand is None or len(cand) == 1:
                w = self.known(k) if cand is None else V.words[cand[0]]
                ids = lm.enc(gap + tc.apply_case(w, case)) + fol
                scores = [s + t for s, t in zip(scores, st.extend([ids] * len(scores)))]
                hist = [(V.idx[w], h, None) for h in hist]
                steps.append(None)
                continue
            seqs_all, first_all = V.render(gap, case)
            seqs = [seqs_all[j] for j in cand]
            first = first_all[torch.tensor(cand, device=lm.device, dtype=torch.long)]
            pool = st.topk(scores, first, seqs, self.beam)
            steps.append(pool)
            st.select([r for _, r, _ in pool])
            tot = st.extend([seqs[x] + fol for _, _, x in pool])
            scores = [scores[r] + t for (_, r, _), t in zip(pool, tot)]
            hist = [(cand[x], hist[r], (len(steps) - 1, p)) for p, (_, r, x) in enumerate(pool)]
        rows = []
        for r in sorted(range(len(scores)), key=lambda r: -scores[r]):
            words, margins, h = [], [], hist[r]
            while h is not None:
                words.append(V.words[h[0]])
                if h[2] is None:
                    margins.append(None)
                else:
                    s, p = h[2]
                    pool = steps[s]
                    sc, row, x = pool[p]
                    rivals = [q[0] for j, q in enumerate(pool) if j != p and q[1] == row and q[2] != x]
                    # no rival from the same parent in the pool: it lost by at least this much
                    margins.append(sc - (max(rivals) if rivals else min(q[0] for q in pool)))
                h = h[1]
            rows.append((scores[r], words[::-1], margins[::-1]))
        return rows, st


def run(lm, bk, n, beam, B, t, q0, log_every=50, max_rounds=64):
    rx = Receiver(lm, bk, n, beam)
    st = Batch(lm, bk.lead_ids(lm))
    out, stats = [], Counter()
    rounds_hist = Counter()
    t0 = time.time()
    blocks = [list(range(s, min(s + B, len(bk.pos)))) for s in range(0, len(bk.pos), B)]
    for b, ks in enumerate(blocks):
        truth = [bk.words[k] for k in ks]
        tag = block_tag(truth, t)
        snap = list(st.ids[0])
        extra, q, rounds = Counter(), q0, 0
        while True:
            rows, st = rx.decode(st, ks, extra)
            stats["decodes"] += 1
            stats["back"] += t                     # the receiver's tag of its best row
            stats["checks"] += 1                   # the sender's ACK/NAK, 1 bit
            _, words, margins = rows[0]
            if block_tag(words, t) == tag:
                break
            # diagnostics only: would a forward tag have caught it in another row?
            if any(w == truth for _, w, _ in rows[1:]):
                stats["other_row_right"] += 1
            if rounds >= max_rounds:
                raise RuntimeError(f"block {b}: no match after {rounds} rounds")
            # Ask: the q least sure open words of the best row; each gets one more hash bit.
            open_ = [j for j, m in enumerate(margins) if m is not None]
            ask = sorted(open_, key=lambda j: margins[j])[:q]
            stats["back"] += log2_choose(len(open_), len(ask))
            for j in ask:
                extra[ks[j]] += 1
                stats["answer"] += 1
                stats["asked_wrong" if words[j] != truth[j] else "asked_right"] += 1
            rounds += 1
            q *= 2
            st = Batch(lm, snap)                   # decode the block again from its start
        rounds_hist[rounds] += 1
        stats["false_accept_words"] += sum(1 for a, c in zip(words, truth) if a != c)
        out += words
        st.select([0])
        if (b + 1) % log_every == 0:
            done = min((b + 1) * B, len(bk.pos))
            print(f"  n={n} block {b + 1}/{len(blocks)}, {time.time() - t0:.0f}s, "
                  f"answers {stats['answer'] / 8:,.0f} B, back {stats['back'] / 8:,.0f} B, "
                  f"rounds/block {sum(r * c for r, c in rounds_hist.items()) / (b + 1):.2f}, "
                  f"asked {stats['asked_wrong']} wrong + {stats['asked_right']} right "
                  f"({done:,} words)", flush=True)
    hashed = sum(1 for k in range(len(bk.pos)) if not bk.full[k])
    return {
        "protocol": "ask", "n": n, "beam": beam, "block": B, "tag_bits": t, "q0": q0,
        "blocks": len(blocks), "hashed": hashed,
        "hash_bits": n * hashed, "answer_bits": stats["answer"], "check_bits": stats["checks"],
        "back_bits": round(stats["back"]),
        "asked_wrong": stats["asked_wrong"], "asked_right": stats["asked_right"],
        "rounds": dict(sorted(rounds_hist.items())), "decodes": stats["decodes"],
        "other_row_right": stats["other_row_right"],
        "false_accept_words": stats["false_accept_words"],
        "exact": out == bk.words, "seconds": round(time.time() - t0, 1),
    }


EDGES = [-3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]


def margin_class(m):
    return sum(1 for e in EDGES if m > e)


class Adaptive:
    """Ideal code lengths from counts both ends keep in step (KT, +1/2)."""

    def __init__(self, k):
        self.k, self.c = k, {}

    def code(self, ctx, x):
        c = self.c.setdefault(ctx, [0] * self.k)
        bits = -math.log2((c[x] + 0.5) / (sum(c) + 0.5 * self.k))
        c[x] += 1
        return bits


def run_mask(lm, bk, n, beam, B, t, kc, log_every=50, max_rounds=64):
    """The sender codes which of the receiver's guesses are wrong.

    Each round the receiver decodes the block and sends back a t-bit tag of
    its best row and, for every open word, its margin class and kc check
    bits of its guess (the guess's hash bits just past the ones it already
    has). The sender answers ACK if the tag matches; else NAK and, for each
    open word, right or wrong, coded with counts per class (no model). A
    right word is fixed; a wrong guess is ruled out, and from a word's
    second wrong guess on the sender adds one more hash bit. A false 'right'
    (wrong guess with equal check bits) shows as a tag miss with no open
    words: the block's words are then opened again with 32 check bits."""
    rx = Receiver(lm, bk, n, beam)
    V = rx.V
    st = Batch(lm, bk.lead_ids(lm))
    flag, mask, klass = Adaptive(2), Adaptive(2), Adaptive(len(EDGES) + 1)
    out, stats, rounds_hist = [], Counter(), Counter()
    t0 = time.time()
    blocks = [list(range(s, min(s + B, len(bk.pos)))) for s in range(0, len(bk.pos), B)]
    for b, ks in enumerate(blocks):
        truth = [bk.words[k] for k in ks]
        tag = block_tag(truth, t)
        snap = list(st.ids[0])
        extra, excl, fixed, tries = Counter(), {}, {}, Counter()
        kb, rnd = kc, 0
        while True:
            rows, st = rx.decode(st, ks, extra, excl, fixed)
            stats["decodes"] += 1
            _, words, margins = rows[0]
            open_ = [j for j, m in enumerate(margins) if m is not None]
            cl = {j: margin_class(margins[j]) for j in open_}
            stats["back"] += t + len(open_) * kb
            stats["back_class"] += sum(klass.code(min(tries[ks[j]], 1), cl[j]) for j in open_)
            ok = block_tag(words, t) == tag
            stats["flag"] += flag.code((min(rnd, 2), bool(open_)), ok)
            if ok:
                break
            if rnd >= max_rounds:
                raise RuntimeError(f"block {b}: no match after {rnd} rounds")
            if not open_:                          # a false 'right' got fixed
                stats["false_right_blocks"] += 1
                fixed.clear()
                kb, rnd = 32, rnd + 1
                st = Batch(lm, snap)
                continue
            for j in open_:
                k = ks[j]
                g, tr = V.h[V.idx[words[j]]], V.h[V.idx[truth[j]]]
                right = not ((g ^ tr) >> (n + extra[k])) & ((1 << kb) - 1)
                ctx = cl[j] if not tries[k] else (min(tries[k], 3), cl[j] // 5)
                stats["mask"] += mask.code(ctx, int(right))
                if right:
                    fixed[k] = V.idx[words[j]]
                    stats["false_right_words"] += words[j] != truth[j]
                else:
                    excl.setdefault(k, set()).add(V.idx[words[j]])
                    tries[k] += 1
                    stats["wrong_marks"] += 1
                    if tries[k] >= 2:
                        extra[k] += 1
                        stats["answer"] += 1
            rnd += 1
            st = Batch(lm, snap)                   # decode the block again from its start
        rounds_hist[rnd] += 1
        stats["false_accept_words"] += sum(1 for a, c in zip(words, truth) if a != c)
        out += words
        st.select([0])
        if (b + 1) % log_every == 0:
            done = min((b + 1) * B, len(bk.pos))
            fwd = stats["flag"] + stats["mask"] + stats["answer"]
            print(f"  n={n} block {b + 1}/{len(blocks)}, {time.time() - t0:.0f}s, "
                  f"feedback forward {fwd / 8:,.0f} B (mask {stats['mask'] / 8:,.0f}, "
                  f"hash bits {stats['answer'] / 8:,.0f}, flags {stats['flag'] / 8:,.0f}), "
                  f"back {(stats['back'] + stats['back_class']) / 8:,.0f} B, "
                  f"rounds/block {sum(r * c for r, c in rounds_hist.items()) / (b + 1):.2f}, "
                  f"{stats['wrong_marks']} wrong guesses ({done:,} words)", flush=True)
    hashed = sum(1 for k in range(len(bk.pos)) if not bk.full[k])
    return {
        "protocol": "mask", "n": n, "beam": beam, "block": B, "tag_bits": t, "guess_check_bits": kc,
        "blocks": len(blocks), "hashed": hashed, "hash_bits": n * hashed,
        "mask_bits": round(stats["mask"]), "flag_bits": round(stats["flag"]),
        "answer_bits": stats["answer"],
        "back_bits": round(stats["back"] + stats["back_class"]),
        "back_class_bits": round(stats["back_class"]),
        "wrong_marks": stats["wrong_marks"], "rounds": dict(sorted(rounds_hist.items())),
        "decodes": stats["decodes"], "false_right_words": stats["false_right_words"],
        "false_right_blocks": stats["false_right_blocks"],
        "false_accept_words": stats["false_accept_words"],
        "exact": out == bk.words, "seconds": round(time.time() - t0, 1),
    }


def measure(lm, bk, n, beam):
    """One beam pass over the whole file, no feedback: the receiver's margin
    for every word on its final path, and which words it got wrong."""
    rx = Receiver(lm, bk, n, beam)
    t0 = time.time()
    ks = list(range(len(bk.pos)))
    rows, _ = rx.decode(Batch(lm, bk.lead_ids(lm)), ks, {})
    _, words, margins = rows[0]
    wrong = [k for k in ks if words[k] != bk.words[k]]
    hashed = sum(1 for m in margins if m is not None)
    return {"n": n, "beam": beam, "hashed": hashed, "wrong": len(wrong),
            "accuracy": 1 - len(wrong) / hashed, "seconds": round(time.time() - t0, 1),
            "margins": [None if m is None else round(m, 3) for m in margins],
            "errors_at": [[k, words[k]] for k in wrong]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--dict", default="data/en_50k.txt")
    ap.add_argument("--dict-size", type=int, default=50000)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--ns", default="8,10", help="hash bits per word, comma-separated")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--block", type=int, default=64, help="words per block")
    ap.add_argument("--tag", type=int, default=24, help="bits of the receiver's check tag")
    ap.add_argument("--q0", type=int, default=2, help="ask: words asked in the first round")
    ap.add_argument("--protocol", choices=["mask", "ask"], default="mask",
                    help="mask: the sender codes which guesses are wrong; ask: the receiver "
                         "asks for more hash bits of its least sure words")
    ap.add_argument("--check-bits", type=int, default=12, help="mask: check bits per guess")
    ap.add_argument("--names", nargs="?", const="first", choices=["first", "all"], default=None)
    ap.add_argument("--bytes", type=int, default=None, help="use only the first N bytes")
    ap.add_argument("--ctx-keep", type=int, default=512)
    ap.add_argument("--ctx-max", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget-mb", type=int, default=None)
    ap.add_argument("--measure", action="store_true",
                    help="one beam pass per n without feedback, logging every word's margin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    bk = Book(a.text, a.dict, a.dict_size, a.bytes, a.names)
    print(f"{bk.name}: {len(bk.data):,} B, {len(bk.words):,} words "
          f"({sum(bk.oov)} spelled, {sum(bk.full) - sum(bk.oov)} names in full)", flush=True)
    lm = LM(a.model, device=a.device, ctx_keep=a.ctx_keep, ctx_max=a.ctx_max,
            budget=a.budget_mb and a.budget_mb * 1e6)
    _, side = side_costs(bk)
    side = {k: v for k, v in side.items() if k != "word"}
    res = {"text": a.text, "name": bk.name, "bytes": len(bk.data), "words": len(bk.words),
           "names": bk.names, "model": a.model, "params": lm.params,
           "ctx": [lm.ctx_keep, lm.ctx_max], "side_bits": side,
           "classic_bits": classic_bits(bk.data), "runs": {}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for n in map(int, a.ns.split(",")):
        if a.measure:
            r = measure(lm, bk, n, a.beam)
            res["runs"][str(n)] = r
            print(f"  n={n}: {r['wrong']:,} wrong of {r['hashed']:,} hashed "
                  f"({r['accuracy']:.2%} right), {r['seconds']:.0f}s", flush=True)
            with open(a.out, "w") as f:
                json.dump(res, f)
            continue
        if a.protocol == "mask":
            r = run_mask(lm, bk, n, a.beam, a.block, a.tag, a.check_bits)
            fwd = sum(side.values()) + r["hash_bits"] + r["mask_bits"] + r["flag_bits"] + r["answer_bits"]
        else:
            r = run(lm, bk, n, a.beam, a.block, a.tag, a.q0)
            fwd = sum(side.values()) + r["hash_bits"] + r["answer_bits"] + r["check_bits"]
        r["forward_bits"] = fwd
        res["runs"][str(n)] = r
        print(f"  n={n}: forward {fwd / 8:,.0f} B ({fwd / len(bk.data):.3f} bits/byte), "
              f"back {r['back_bits'] / 8:,.0f} B, exact {r['exact']}, rounds {r['rounds']}, "
              f"{r['seconds']:.0f}s", flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
