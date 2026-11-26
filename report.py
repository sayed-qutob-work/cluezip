#!/usr/bin/env python3
"""Tables from wordhash.py runs: results/v1/<book>/<model>.json.

Usage: python -I report.py [results/v1]
"""
import glob
import json
import os
import sys

# Published LM compressor results on the same files (bellard.org/ts_zip,
# ts_zip 2024-03-02, RWKV 169M).
TS_ZIP = {"alice29": 21713, "book1": 137477}

root = sys.argv[1] if len(sys.argv) > 1 else "results/v1"
B = lambda bits: f"{bits / 8:,.0f} B"


def names(r):
    """None, "first" or "all" (older runs stored True for "first")."""
    v = r.get("names")
    return "first" if v is True else v or None


NAMES = {None: "", "first": " + names in full, first time", "all": " + names always in full"}


def label(r):
    return r["model"].split("/")[-1] + NAMES[names(r)]


def bpb(bits, r):
    return f"{bits / r['bytes']:.3f}"


for book in sorted(os.listdir(root)):
    # One entry per model: beam-only runs (--no-forced) merge into the main one.
    # Runs with --names (names sent in full) are kept apart from plain ones.
    by_model = {}
    for f in sorted(glob.glob(f"{root}/{book}/*.json")):
        r = json.load(open(f))
        key = (r["model"], names(r))
        m = by_model.get(key)
        if m is None:
            by_model[key] = r
        else:
            main, extra = (r, m) if "per_n" in r else (m, r)
            main.setdefault("beam", {}).update(extra.get("beam", {}))
            by_model[key] = main
    runs = sorted(by_model.values(), key=lambda r: (r["params"], list(NAMES).index(names(r))))
    if not runs:
        continue
    r0 = runs[0]
    print(f"## {book}: {r0['bytes']:,} B, {r0['tokens']:,} tokens, {r0['words']:,} words "
          f"({r0['spelled']:,} spelled out on first use), dictionary {r0['dict']:,}\n")

    side = r0["side_bits"]
    tot = sum(side.values())
    print("Side channel, model-free at both ends (layer A shapes, C layout, spellings, header):")
    print(f"A {B(side.get('A', 0))}, C {B(side.get('C', 0))}, spellings {B(side.get('oov', 0))}, "
          f"header {B(side.get('hdr', 0))} = {B(tot)} ({tot / r0['tokens']:.2f} bits/token)\n")

    print("| method | size | bits/byte |")
    print("|---|---|---|")
    for k, v in r0["classic_bits"].items():
        print(f"| {k} | {B(v)} | {bpb(v, r0)} |")
    nm = r0["no_model"]
    print(f"| no model: dictionary index per word + side channel | {B(nm['dictionary index'])} "
          f"| {bpb(nm['dictionary index'], r0)} |")
    if nm["frequency order"]:
        n, v = min(nm["frequency order"].items(), key=lambda kv: kv[1])
        print(f"| no model: hash + rank by word frequency (best n = {n}) | {B(v)} | {bpb(v, r0)} |")
    for r in runs:
        m = label(r)
        if "per_n" in r:
            n, p = min(r["per_n"].items(), key=lambda kv: kv[1]["lossless_bits"])
            print(f"| {m}: hash + rank, sender runs the model (best n = {n}) "
                  f"| {B(p['lossless_bits'])} | {bpb(p['lossless_bits'], r)} |")
        for n, b in sorted(r.get("beam", {}).items(), key=lambda kv: int(kv[0])):
            if b.get("size_bits"):
                print(f"| {m}: hash only, {n} bits, lossy ({b['accuracy']:.1%} of hashed words right) "
                      f"| {B(b['size_bits'])} | {bpb(b['size_bits'], r)} |")
        print(f"| {m}: LM at both ends (exact file) | {B(r['lm_exact_bits'])} "
              f"| {bpb(r['lm_exact_bits'], r)} |")
    if book in TS_ZIP:
        print(f"| ts_zip, published (RWKV 169M, LM at both ends) | {TS_ZIP[book]:,} B "
              f"| {8 * TS_ZIP[book] / r0['bytes']:.3f} |")
    print()

    forced = [r for r in runs if "per_n" in r]
    if forced:
        ns = sorted(int(n) for n in forced[0]["per_n"])
        print("Lossless size by hash bits (sender runs the model; total incl. side channel):")
        print("| model | " + " | ".join(f"{n}" for n in ns) + " |")
        print("|---|" + "---|" * len(ns))
        for r in forced:
            print(f"| {label(r)} | "
                  + " | ".join(B(r["per_n"][str(n)]["lossless_bits"]) for n in ns) + " |")
        fo = r0["no_model"]["frequency order"]
        if fo:
            print("| frequency order (no model) | " + " | ".join(B(fo[str(n)]) for n in ns) + " |")
        print("\nReceiver's top pick right, true text so far (share of hashed words):")
        print("| model | " + " | ".join(f"{n}" for n in ns) + " |")
        print("|---|" + "---|" * len(ns))
        for r in forced:
            print(f"| {label(r)} | "
                  + " | ".join(f"{r['per_n'][str(n)]['top1']:.1%}" for n in ns) + " |")
        print()

    beams = [(r, n, b) for r in runs for n, b in r.get("beam", {}).items()]
    if beams:
        print("Hash-only receiver, beam search, no corrections:")
        print("| model | bits | beam | words | right | seconds | most common errors (true->picked) |")
        print("|---|---|---|---|---|---|---|")
        for r, n, b in sorted(beams, key=lambda t: (t[0]["params"], int(t[1]))):
            errs = ", ".join(f"{e} x{c}" for e, c in b["top_errors"][:6])
            print(f"| {label(r)} | {n} | {b['beam']} | {b['words']:,} "
                  f"| {b['accuracy']:.2%} | {b['seconds']:.0f} | {errs} |")
        print()
