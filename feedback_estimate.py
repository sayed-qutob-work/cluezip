"""On paper, from one --measure pass (feedback.py) and the forced pass
(wordhash.py): what the feedback protocol would cost, without running it.

For each block: rank its hashed words by the receiver's margin (least sure
first). The receiver asks q0 words, then twice as many each round, until it
has asked every wrong word; each asked word gets one extra hash bit per round
until the model's top pick (given the true text so far, from the forced
pass) is right. Assumes answers don't flip other words (no beam chaos), so
it is a lower bound on rounds and asks.

    python -I feedback_estimate.py results/v2/alice29/SmolLM2-135M.measure.json \\
        results/v1/alice29/SmolLM2-135M.json [WORDS]

WORDS: only the first WORDS words (to compare with a run on a slice).
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wordhash import rank_at   # noqa: E402


def log2_choose(m, q):
    return (math.lgamma(m + 1) - math.lgamma(q + 1) - math.lgamma(m - q + 1)) / math.log(2)


def main():
    meas, forced = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    rows = forced["rows"]
    side = sum(meas["side_bits"].values())
    ppmd = min(v for k, v in meas["classic_bits"].items() if k.startswith("PPMd"))
    print(f"{meas['name']}: side channel {side / 8:,.0f} B, PPMd {ppmd / 8:,.0f} B")
    for n, r in meas["runs"].items():
        n = int(n)
        mg = r["margins"][:int(sys.argv[3])] if len(sys.argv) > 3 else r["margins"]
        wrong = {k for k, _ in r["errors_at"] if k < len(mg)}
        H = sum(1 for m in mg if m is not None)
        print(f"\nn={n}: {len(wrong):,} wrong of {H:,} hashed ({len(wrong) / H:.1%}), {r['seconds']:.0f}s")
        print("| block | clean | wrong/block | errors in least-sure 2 / 8 / 16 | asks | rounds/block "
              "| answers: optimistic - pessimistic | back | forward, sender's tag | forward, receiver checks |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for B in (32, 64, 128):
            t = 24
            clean = asks = rounds_sum = 0
            caught = [0, 0, 0]
            opt = pes = back = 0.0
            nblocks = 0
            for s0 in range(0, len(mg), B):
                ks = [k for k in range(s0, min(s0 + B, len(mg))) if mg[k] is not None]
                nblocks += 1
                bad = [k for k in ks if k in wrong]
                if not bad:
                    clean += 1
                    continue
                order = sorted(ks, key=lambda k: mg[k])
                pos = {k: j for j, k in enumerate(order)}
                for c, q in zip(range(3), (2, 8, 16)):
                    caught[c] += sum(1 for k in bad if pos[k] < q)
                need = max(pos[k] for k in bad) + 1        # ask down to the last wrong word
                q, asked, rnd, first = 2, 0, 0, {}
                while asked < need:
                    for k in order[asked:asked + q]:
                        first[k] = rnd
                    back += log2_choose(len(ks) - asked, min(q, len(ks) - asked)) + 1
                    asked, q, rnd = min(asked + q, len(ks)), q * 2, rnd + 1
                asks += asked
                done = {}
                for k in order[:asked]:
                    extra = 1
                    if k in wrong:
                        while rank_at(rows[k], n + extra) > 1 and n + extra < 64:
                            extra += 1
                    done[k] = first[k] + extra             # the round after which k is right
                R = max(done.values())
                opt += sum(done[k] - first[k] for k in done)
                pes += sum(R - first[k] for k in done)     # every asked word gets a bit each round
                rounds_sum += R
            checks = nblocks + rounds_sum                  # one tag check per decode
            base = side + n * H + opt
            f1, f2 = base + nblocks * t, base + checks
            back_total = back + checks * t
            share = [f"{c / len(wrong):.0%}" for c in caught]
            print(f"| {B} | {clean / nblocks:.0%} | {len(wrong) / nblocks:.1f} | {' / '.join(share)} "
                  f"| {asks:,} | {rounds_sum / nblocks:.1f} | {opt / 8:,.0f} - {pes / 8:,.0f} B "
                  f"| {back_total / 8:,.0f} B | {f1 / 8:,.0f} B ({f1 / ppmd - 1:+.0%}) "
                  f"| {f2 / 8:,.0f} B ({f2 / ppmd - 1:+.0%}); pessimistic {(f2 + pes - opt) / 8:,.0f} B |")
        lo = sorted(m for m in mg if m is not None)
        cut = [lo[int(len(lo) * f)] for f in (0.05, 0.1, 0.2)]
        for f, c in zip((5, 10, 20), cut):
            got = sum(1 for k in wrong if mg[k] <= c)
            print(f"  least-sure {f}% of words (margin <= {c:.2f} nats) hold {got / len(wrong):.0%} of the errors")


if __name__ == "__main__":
    main()
