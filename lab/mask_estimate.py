"""On paper: "the sender codes which words are wrong" protocol.

Round 1: the receiver decodes, sends back for every hashed word a check of
its guess (k more hash bits of the guessed word) and its margin class. The
sender, who has no model, codes the right/wrong mask with adaptive counts
per class (both sides learn the same counts). Right words become fixed.
Round 2+: for each wrong word the receiver, now with the true context around
it and its old guess excluded, ranks the bucket; the sender codes the true
word's rank with adaptive counts (escape: index in the bucket).

Proxies: round-1 errors and margins come from the one-pass measurement
(errors spread across blocks there, so this overcounts them); the rank in
round 2 is the forced-pass rank (true context), minus one when it is >= 2
(the old guess, now excluded, most likely ranked above the truth).

    python -I mask_estimate.py MEASURE.json FORCED.json
"""
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordhash import rank_at  # noqa: E402

EDGES = [-3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]


def cls(m):
    return sum(1 for e in EDGES if m > e)


def adaptive_binary(seq):
    """seq: (class, bit) in order; KT counts per class. Returns bits."""
    c = {}
    bits = 0.0
    for k, b in seq:
        n0, n1 = c.get(k, (0, 0))
        p = ((n1 if b else n0) + 0.5) / (n0 + n1 + 1)
        bits -= math.log2(p)
        c[k] = (n0 + (not b), n1 + b)
    return bits


def adaptive_rank(ranks, cap, esc_bits):
    """PPM-C style: counts of ranks 1..cap, escape to esc_bits."""
    cnt, bits = Counter(), 0.0
    for r in ranks:
        tot, dist = sum(cnt.values()), len(cnt)
        if r <= cap and cnt[r]:
            bits -= math.log2(cnt[r] / (tot + dist))
        else:
            bits -= math.log2(dist / (tot + dist)) if dist else 0
            bits += esc_bits if r > cap else math.log2(cap)
        cnt[min(r, cap + 1) if r > cap else r] += 1
    return bits


meas, forced = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
rows = forced["rows"]
side = sum(meas["side_bits"].values())
ppmd = min(v for k, v in meas["classic_bits"].items() if k.startswith("PPMd"))
model_words = -sum(r["lp"] for r, m in zip(rows, meas["runs"]["8"]["margins"]) if m is not None) / math.log(2)
print(f"{meas['name']}: side {side / 8:,.0f} B, PPMd {ppmd / 8:,.0f} B, "
      f"model's own cost of the hashed words {model_words / 8:,.0f} B")
for n, r in meas["runs"].items():
    n = int(n)
    mg = r["margins"][:int(sys.argv[3])] if len(sys.argv) > 3 else r["margins"]
    wrong = {k for k, _ in r["errors_at"] if k < len(mg)}
    hashed = [k for k, m in enumerate(mg) if m is not None]
    H = len(hashed)
    seq = [(cls(mg[k]), k in wrong) for k in hashed]
    mask = adaptive_binary(seq)
    p = len(wrong) / H
    h0 = -(p * math.log2(p) + (1 - p) * math.log2(1 - p)) * H
    ranks = []
    for k in sorted(wrong):
        rr = rank_at(rows[k], n)
        ranks.append(1 if rr == 1 else rr - 1)
    esc = 15.5 - n
    corr = adaptive_rank(ranks, 64, esc)
    gamma = sum(2 * math.floor(math.log2(x)) + 1 for x in ranks)
    fwd = side + n * H + mask + corr
    per = Counter(min(x, 9) for x in ranks)
    print(f"\nn={n}: {len(wrong):,} wrong of {H:,} ({p:.1%})")
    print(f"  mask: {mask / 8:,.0f} B with margin classes (no classes: {h0 / 8:,.0f} B)")
    print(f"  correction ranks: {corr / 8:,.0f} B adaptive (Elias gamma {gamma / 8:,.0f} B); "
          f"rank 1: {per[1] / len(ranks):.0%}, 2: {per[2] / len(ranks):.0%}, 3-8: "
          f"{sum(per[i] for i in range(3, 9)) / len(ranks):.0%}, 9+: {per[9] / len(ranks):.0%}")
    print(f"  forward: side {side / 8:,.0f} + hash {n * H / 8:,.0f} + mask {mask / 8:,.0f} + "
          f"corrections {corr / 8:,.0f} = {fwd / 8:,.0f} B ({fwd / ppmd - 1:+.0%} vs PPMd)")
    for kb in (8, 12, 16):
        print(f"  back with {kb}-bit guess checks + 5-bit class: {H * (kb + 5) / 8:,.0f} B "
              f"(+ the lists for wrong words); false 'right' expected {len(wrong) * 2 ** -kb:.2f} words")
