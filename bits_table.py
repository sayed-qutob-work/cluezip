#!/usr/bin/env python3
"""How many hash bits does each word need? Price fixed and variable schemes.

Pass 1 (GPU, --out): with the true text so far, find every dictionary word
the model scores above the true word ("beaters"). A word's first-token
probability is an upper bound on its full probability, so only words whose
first token beats the true word need exact scoring. For each beater we keep
how many low hash bits it shares with the true word, its length and its
frequency rank. That is enough to get the true word's rank under any hash
size or variable-bit rule, without running the model again.

Pass 2 (--analyze): print tables for fixed bits, sender-side rules and the
ideal variable-bit scheme.

Usage:
  python -I bits_table.py --text data/canterbury/alice29.txt --dict data/en_50k.txt \
      --model HuggingFaceTB/SmolLM2-135M --out results/bits_SmolLM2-135M.json
  python -I bits_table.py --analyze results/bits_SmolLM2-135M.json
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def tz(x):
    """Number of low bits two hashes share (their XOR's trailing zeros)."""
    return 64 if x == 0 else (x & -x).bit_length() - 1


def gamma_bits(x):
    return 2 * int(math.log2(x)) + 1


# ------------------------------------------------------------- pass 1 ----

def measure(a):
    import torch
    from feasibility import ATTACH, Scorer, h64, load_dict, load_tokens, render

    toks = load_tokens(a.text, a.tokens)
    words, freq = load_dict(a.dict, a.dict_size)
    widx = {w: i for i, w in enumerate(words)}
    H = [h64(w) for w in words]
    order = sorted(range(len(words)), key=lambda i: -freq[words[i]])
    frank = [0] * len(words)
    for r, i in enumerate(order):
        frank[i] = r

    sc = Scorer(a.model, a.ctx, "cuda")
    dev = sc.device
    # Two renderings: normal (" word") and after "-" ("word").
    ids_v = [[sc.enc(w if (w in ATTACH or v) else " " + w) for w in words]
             for v in (0, 1)]
    first_v = [torch.tensor([x[0] for x in ids], device=dev) for ids in ids_v]

    @torch.no_grad()
    def tail(out, id_lists, chunk=96):
        """Log-prob of tokens 2..L of each id list, given the prefix cache."""
        res = torch.zeros(len(id_lists), device=dev)
        multi = [j for j, x in enumerate(id_lists) if len(x) > 1]
        for c0 in range(0, len(multi), chunk):
            sel = multi[c0:c0 + chunk]
            m1 = max(len(id_lists[j]) for j in sel) - 1
            inp, tgt, mask = [], [], []
            for j in sel:
                x = id_lists[j]
                pad = m1 - (len(x) - 1)
                inp.append(x[:-1] + [sc.start] * pad)
                tgt.append(x[1:] + [sc.start] * pad)
                mask.append([1.0] * (len(x) - 1) + [0.0] * pad)
            pkv = copy.deepcopy(out.past_key_values)
            pkv.batch_repeat_interleave(len(sel))
            o2 = sc.model(input_ids=torch.tensor(inp, device=dev),
                          past_key_values=pkv, use_cache=True)
            logits = o2.logits.float()
            t = torch.tensor(tgt, device=dev)
            lp = (logits.gather(2, t.unsqueeze(-1)).squeeze(-1)
                  - torch.logsumexp(logits, -1)) * torch.tensor(mask, device=dev)
            res[torch.tensor(sel, device=dev)] = lp.sum(1)
        return res

    rows, prefix, t0 = [], [], time.time()
    with torch.no_grad():
        for i, t in enumerate(toks):
            prev = toks[i - 1] if i else None
            v = 1 if prev == "-" else 0
            ctx = [sc.start] + prefix[-sc.ctx:]
            out = sc.model(input_ids=torch.tensor([ctx], device=dev), use_cache=True)
            lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
            tids = sc.enc(render(t, prev))
            s_t = (lp0[tids[0]] + tail(out, [tids])[0]).item()
            row = {"tok": t, "oov": t not in widx, "lp": s_t}
            if not row["oov"]:
                ti = widx[t]
                ub = lp0[first_v[v]]
                cand = [j for j in torch.nonzero(ub > s_t).flatten().tolist() if j != ti]
                beat = []
                if cand:
                    ex = ub[torch.tensor(cand, device=dev)] + tail(
                        out, [ids_v[v][j] for j in cand])
                    beat = [cand[k] for k in torch.nonzero(ex > s_t).flatten().tolist()]
                row["len"] = len(t)
                row["frank"] = frank[ti]
                row["beaters"] = [[tz(H[j] ^ H[ti]), len(words[j]), frank[j]] for j in beat]
            rows.append(row)
            prefix += tids
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(toks)}  {time.time() - t0:.0f}s", flush=True)

    json.dump({"model": a.model, "params": sc.params, "dict": len(words),
               "seconds": round(time.time() - t0, 1), "rows": rows}, open(a.out, "w"))
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


# ------------------------------------------------------------- pass 2 ----

def p_right(row, n_of):
    """Chance the true word is the receiver's top pick when each word w is
    sent with n_of(len, frank) bits. A beater c is a live candidate if its
    own n_c bits match the stream: the low min(n_c, n_t) bits must agree,
    and any bits past the true word's n_t (which belong to the next word)
    match by chance, with probability 2^-(n_c - n_t)."""
    n_t = n_of(row["len"], row["frank"])
    p = 1.0
    for tzc, lc, fc in row["beaters"]:
        n_c = n_of(lc, fc)
        if tzc >= min(n_c, n_t):
            p *= 1.0 - 2.0 ** -max(0, n_c - n_t)
            if p == 0.0:
                break
    return p


def oov_bits(row):
    return gamma_bits(len(row["tok"])) + 5 * len(row["tok"])


def analyze(path):
    d = json.load(open(path))
    rows = d["rows"]
    N = len(rows)
    inv = [r for r in rows if not r["oov"]]
    name = d["model"].split("/")[-1]
    print(f"{name} ({d['params'] / 1e6:.0f}M), {N} tokens, dictionary {d['dict']:,}, "
          f"OOV {N - len(inv)}\n")

    ac = -sum(r["lp"] for r in rows) / math.log(2)
    print(f"LM at both ends (arithmetic coding): {ac / N:.2f} bits/token, {ac / 8:,.0f} B\n")

    # Fixed n -----------------------------------------------------------
    print("Fixed bits per word")
    print("| bits | words per bucket | right (true text so far) "
          "| hash-only size | + corrections (lossless) |")
    print("|---|---|---|---|---|")
    for n in range(0, 17):
        right = sum(1 for r in inv if not any(b[0] >= n for b in r["beaters"])) / N
        bits, last, errs = n * N + gamma_bits(N) + 64, -1, 0
        for i, r in enumerate(rows):
            if r["oov"]:
                code, extra = 1, oov_bits(r)
            else:
                rank = 1 + sum(1 for b in r["beaters"] if b[0] >= n)
                if rank == 1:
                    continue
                code, extra = rank, 0
            errs += 1
            bits += gamma_bits(i - last) + gamma_bits(code) + extra
            last = i
        bits += gamma_bits(errs + 1)
        print(f"| {n} | {d['dict'] / 2 ** n:,.0f} | {right:.1%} | {n * N / 8:,.0f} B "
              f"| {bits / 8:,.0f} B ({bits / N:.2f} bits/word) |")

    # Ideal variable bits (sender runs the model) ------------------------
    nstar = [0 if not r["beaters"] else 1 + max(b[0] for b in r["beaters"]) for r in inv]
    cnt = Counter(nstar)
    H = -sum(c / len(nstar) * math.log2(c / len(nstar)) for c in cnt.values())
    var_bits = sum(nstar) + H * len(nstar) + sum(oov_bits(r) + 8 for r in rows if r["oov"])
    print(f"\nBits each word needs (ideal, sender runs the model): mean "
          f"{sum(nstar) / len(nstar):.2f}, plus {H:.2f} bits to say how many "
          f"= {var_bits / N:.2f} bits/word, {var_bits / 8:,.0f} B")
    print("Distribution: " + ", ".join(
        f"{k}:{cnt[k] / len(nstar):.0%}" for k in sorted(cnt) if cnt[k] / len(nstar) >= 0.01))

    # Sender rules with no model ----------------------------------------
    def report(title, rules):
        print(f"\n{title}")
        print("| rule | bits/word | size | right |")
        print("|---|---|---|---|")
        pts = []
        for label, f in rules:
            size = sum(f(len(r["tok"]), r.get("frank", 10 ** 9)) for r in rows)
            right = sum(p_right(r, f) for r in inv) / N
            pts.append((size, right, label))
        # Keep the Pareto front: no other rule is both smaller and better.
        pts.sort()
        best, front = -1.0, []
        for p in pts:
            if p[1] > best:
                front.append(p)
                best = p[1]
        for size, right, label in front:
            if right >= 0.90:
                print(f"| {label} | {size / N:.2f} | {size / 8:,.0f} B | {right:.1%} |")
        return front

    clamp = lambda x, lo, hi: max(lo, min(hi, x))
    fixed = [(f"fixed {n}", (lambda n: lambda l, fr: n)(n)) for n in range(6, 17)]
    f_fixed = report("Fixed bits, hash-only (for comparison)", fixed)

    by_len = []
    for a in range(0, 11):
        for b in (0.5, 1.0, 1.5, 2.0):
            for hi in (12, 14, 16):
                f = (lambda a, b, hi: lambda l, fr: clamp(round(a + b * l), 1, hi))(a, b, hi)
                by_len.append((f"{a} + {b}*letters, max {hi}", f))
    f_len = report("Bits from word length (sender: no model, no table)", by_len)

    tiers = []
    for K in (16, 64, 256, 1024, 4096):
        for n1 in range(2, 11):
            for n2 in range(8, 17):
                if n2 > n1:
                    f = (lambda K, n1, n2: lambda l, fr: n1 if fr < K else n2)(K, n1, n2)
                    tiers.append((f"top {K} words: {n1}, rest: {n2}", f))
    f_tier = report("Two tiers: a list of the top K words (sender: small table, no model)", tiers)

    # Summary -----------------------------------------------------------
    def need(front, target):
        ok = [s_ for s_, r_, _ in front if r_ >= target]
        return f"{min(ok) / N:.1f}" if ok else "-"
    targets = (0.95, 0.97, 0.98, 0.99)
    print("\nSummary: fewest bits per word to get this share of words right")
    print("| scheme | sender needs | " + " | ".join(f"{t:.0%}" for t in targets) + " |")
    print("|---|---|" + "---|" * len(targets))
    for label, sender, front in (
            ("fixed bits", "hash only", f_fixed),
            ("bits from word length", "hash only", f_len),
            ("two tiers (top-K list)", "hash + small list", f_tier)):
        print(f"| {label} | {sender} | " + " | ".join(need(front, t) for t in targets) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze")
    ap.add_argument("--text")
    ap.add_argument("--dict")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--dict-size", type=int, default=50000)
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze)
    else:
        measure(a)


if __name__ == "__main__":
    main()
