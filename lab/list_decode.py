"""On paper: how many failed blocks could the receiver fix by itself, by
trying versions of the block against the tag (no asking)? A version swaps up
to e of the block's L least-sure words for their runner-up. Proxy for "the
true word is the runner-up": its rank in the bucket given the true text so
far is 2 (forced pass). Versions tried = sum_{j<=e} C(L, j); each doubling
costs about one more tag bit to keep false matches as rare."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordhash import rank_at  # noqa: E402

meas, forced = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
rows = forced["rows"]
for n, r in meas["runs"].items():
    n = int(n)
    mg, wrong = r["margins"], {k for k, _ in r["errors_at"]}
    print(f"\nn={n}: {len(wrong):,} wrong; true word is the runner-up (true context) for "
          f"{sum(1 for k in wrong if rank_at(rows[k], n) == 2) / len(wrong):.0%} of them")
    for B in (32, 64):
        for L, e in ((8, 1), (16, 2), (24, 3)):
            vers = sum(math.comb(L, j) for j in range(e + 1))
            nb = failed = fixed = 0
            for s0 in range(0, len(mg), B):
                ks = [k for k in range(s0, min(s0 + B, len(mg))) if mg[k] is not None]
                nb += 1
                bad = [k for k in ks if k in wrong]
                if not bad:
                    continue
                failed += 1
                least = set(sorted(ks, key=lambda k: mg[k])[:L])
                if len(bad) <= e and all(k in least and rank_at(rows[k], n) == 2 for k in bad):
                    fixed += 1
            print(f"  block {B}, swap up to {e} of the {L} least sure ({vers:,} versions, "
                  f"+{math.log2(vers):.1f} tag bits): fixes {fixed / max(failed, 1):.0%} of {failed:,} failed blocks "
                  f"({failed / nb:.0%} of blocks fail)")
