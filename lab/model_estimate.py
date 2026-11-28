"""On paper: design 2 ("mask") with a different receiver model, from that
model's forced pass alone (no beam run, no GPU).

Proxy: for each hashed word (names every time), replay the protocol in the
true context. The candidates the model ranks above the true word (the
forced pass's `b` counts, by how many low hash bits they share with it) come
up as guesses in random order; each is a wrong guess, and from a word's
second wrong guess on the sender adds one hash bit, which drops the
candidates that don't share it. That gives wrong guesses W and extra hash
bits A per word.

The real protocol decodes a whole block at once, so a wrong word can spoil
the next ones: it makes more wrong guesses than the proxy. Calibrate on the
SmolLM2-135M runs (real W and A over proxy W and A), then apply the factors
to other models' forced passes. The mask is priced as its binary entropy
over all checks (every word confirmed once, plus every wrong guess), times
the gain the margin classes gave in the real runs.

    python -I lab/model_estimate.py
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordhash import Book, side_costs  # noqa: E402

DICT, DICT_SIZE = "data/en_50k.txt", 50000
CALIB = [  # (forced pass, real design-2 run, n)
    ("results/v1/alice29/SmolLM2-135M.json", "results/v2/alice29/SmolLM2-135M.mask-n4.json", 4),
    ("results/v1/alice29/SmolLM2-135M.json", "results/v2/alice29/SmolLM2-135M.mask-n5.json", 5),
    ("results/v1/alice29/SmolLM2-135M.json", "results/v2/alice29/SmolLM2-135M.mask.json", 6),
    ("results/v1/book1/SmolLM2-135M.json", "results/v2/book1/SmolLM2-135M.mask-n5.json", 5),
    ("results/v1/book1/SmolLM2-135M.json", "results/v2/book1/SmolLM2-135M.mask-n4.json", 4),
]
SWEEP = ["gpt2", "SmolLM2-135M", "Qwen2.5-0.5B", "SmolLM2-360M", "Qwen2.5-1.5B"]
_books = {}


def book(forced):
    key = (forced["text"], forced["bytes"])
    if key not in _books:
        nb = forced["bytes"] if forced["bytes"] < os.path.getsize(forced["text"]) else None
        bk = Book(forced["text"], DICT, DICT_SIZE, nb, "all")
        assert len(bk.pos) == len(forced["rows"]), (len(bk.pos), len(forced["rows"]))
        _, side = side_costs(bk)
        _books[key] = (bk, sum(v for k, v in side.items() if k != "word"))
    return _books[key]


def proxy(forced, n, seed=1):
    """Wrong guesses, extra hash bits and hashed words, in the true context."""
    bk, _ = book(forced)
    rnd = random.Random(seed)
    W = A = H = 0
    for row, full in zip(forced["rows"], bk.full):
        if full:
            continue
        H += 1
        above = [t for t, c in row.get("b", ()) if t >= n for _ in range(c)]
        rnd.shuffle(above)
        extra = tries = 0
        for t in above:
            if t >= n + extra:          # still in the bucket: the receiver guesses it
                tries += 1
                if tries >= 2:
                    extra += 1
        W += tries
        A += max(0, tries - 1)
    return W, A, H


def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def entropy_mask(W, H):
    return (H + W) * h2(W / (H + W))


def main():
    print("Calibration, SmolLM2-135M (real / proxy):")
    print("| text | n | proxy W | real W | W factor | proxy A | real A | A factor | mask gain |")
    print("|---|---|---|---|---|---|---|---|---|")
    fac = []
    for fp, rp, n in CALIB:
        forced, run = json.load(open(fp)), json.load(open(rp))["runs"][str(n)]
        W, A, H = proxy(forced, n)
        assert H == run["hashed"], (H, run["hashed"])
        cw, ca = run["wrong_marks"] / W, run["answer_bits"] / A
        g = run["mask_bits"] / entropy_mask(run["wrong_marks"], H)
        fac.append((forced["name"], n, W / H, cw, ca, g, run))
        print(f"| {forced['name']} | {n} | {W:,} | {run['wrong_marks']:,} | {cw:.2f} | {A:,} | "
              f"{run['answer_bits']:,} | {ca:.2f} | {g:.3f} |")

    # book1 factors, interpolated in the proxy's wrong guesses per word
    b1 = sorted((x for x in fac if x[0] == "book1"), key=lambda x: x[2])

    def factors(wph):
        (_, _, x0, w0, a0, g0, _), (_, _, x1, w1, a1, g1, _) = b1
        f = min(1.0, max(0.0, (wph - x0) / (x1 - x0)))
        return w0 + f * (w1 - w0), a0 + f * (a1 - a0), g0 + f * (g1 - g0)

    for n in (4, 5):
        real = next(x[6] for x in b1 if x[1] == n)
        per_block_flags = real["flag_bits"] / real["blocks"]
        back_per_check = (real["back_bits"] - real["tag_bits"] * real["decodes"]) / (real["hashed"] + real["wrong_marks"])
        print(f"\nbook1, first 150,000 B, n={n}, design 2 on paper (names every time, 32-word blocks):")
        print("| receiver | params | LM at both ends | wrong guesses | extra hash bits | mask "
              "| feedback forward | total forward | vs PPMd | vs 135M | back (approx.) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        out = {}
        for m in SWEEP:
            forced = json.load(open(f"results/v1/book1/{m}.150k.json"))
            bk, side = book(forced)
            W0, A0, H = proxy(forced, n)
            cw, ca, g = factors(W0 / H)
            W, A = cw * W0, ca * A0
            mask = g * entropy_mask(W, H)
            blocks = math.ceil(len(bk.pos) / 32)
            fb = mask + A + per_block_flags * blocks
            total = side + n * H + fb
            dec = real["decodes"] * W / real["wrong_marks"]     # decodes scale with wrong guesses
            back = back_per_check * (H + W) + real["tag_bits"] * dec
            ppmd = min(v for k, v in forced["classic_bits"].items() if k.startswith("PPMd"))
            out[m] = (forced, W, A, mask, fb, total, back, ppmd)
        base = out["SmolLM2-135M"][5]
        for m, (forced, W, A, mask, fb, total, back, ppmd) in out.items():
            print(f"| {m} | {forced['params'] / 1e6:,.0f}M | {forced['lm_exact_bits'] / 8:,.0f} B | {W:,.0f} | "
                  f"{A / 8:,.0f} B | {mask / 8:,.0f} B | {fb / 8:,.0f} B | {total / 8:,.0f} B | "
                  f"{total / ppmd - 1:+.1%} | {total / base - 1:+.1%} | {back / 8:,.0f} B |")
        print(f"(side channel {side / 8:,.0f} B and hash {n * H / 8:,.0f} B are the same for every model; "
              f"PPMd on the slice {ppmd / 8:,.0f} B)")


if __name__ == "__main__":
    main()
