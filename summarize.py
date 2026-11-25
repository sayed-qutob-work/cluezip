#!/usr/bin/env python3
"""Print a comparison table from results/*.json (written by feasibility.py)."""
import glob
import json
import sys

files = sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else "results") + "/*.json"))
runs = [json.load(open(f)) for f in files if not f.endswith("smoke.json")]
runs.sort(key=lambda r: r["params"])
if not runs:
    sys.exit("no results yet")

r0 = runs[0]
B = lambda bits: f"{bits / 8:,.0f} B"
print(f"Text: {r0['tokens']} tokens, {r0['bytes']:,} bytes normalized, "
      f"dictionary {r0['dict']:,}, OOV {r0['oov']}\n")
print("Classic compressors on the same text:",
      ", ".join(f"{k} {B(v)}" for k, v in r0["baselines_bits"].items()), "\n")

ns = sorted(int(n) for n in r0["per_n"])
print("Top-1 accuracy, true text so far (frequency-only baseline in brackets):")
print("| model | params | " + " | ".join(f"{n} bits" for n in ns) + " |")
print("|---|---|" + "---|" * len(ns))
for r in runs:
    cells = [f"{r['per_n'][str(n)]['lm_top1']:.1%} ({r['per_n'][str(n)]['uni_top1']:.0%})"
             for n in ns]
    print(f"| {r['model'].split('/')[-1]} | {r['params'] / 1e6:.0f}M | " + " | ".join(cells) + " |")

print("\nLossless size (hashes + corrections; the sender runs the model too):")
print("| model | " + " | ".join(f"{n} bits" for n in ns) + " | best | LM at both ends |")
print("|---|" + "---|" * (len(ns) + 2))
for r in runs:
    sizes = {n: r["per_n"][str(n)]["lm_lossless_bits"] for n in ns}
    best = min(sizes, key=sizes.get)
    print(f"| {r['model'].split('/')[-1]} | " + " | ".join(B(sizes[n]) for n in ns)
          + f" | {B(sizes[best])} at {best} | {B(r['lm_arith_bits'])} |")
uni = {n: r0["per_n"][str(n)]["uni_lossless_bits"] for n in ns}
bu = min(uni, key=uni.get)
print(f"| frequency only | " + " | ".join(B(uni[n]) for n in ns) + f" | {B(uni[bu])} at {bu} | - |")

print("\nHash-only sender, beam search, no corrections (word accuracy):")
bn = sorted(int(n) for n in r0["beam"])
print("| model | " + " | ".join(f"{n} bits ({B(n * r0['beam'][str(n)]['tokens'])} "
                                 f"for {r0['beam'][str(n)]['tokens']} tokens)" for n in bn) + " |")
print("|---|" + "---|" * len(bn))
for r in runs:
    print(f"| {r['model'].split('/')[-1]} | "
          + " | ".join(f"{r['beam'][str(n)]['accuracy']:.1%}" for n in bn) + " |")
