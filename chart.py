"""The report's one chart: the sender's bits against the bits sent back, one
point per hash size, for the design-2 runs on both books. Writes an SVG with
no dependencies; it follows the viewer's light or dark setting.

    python -I chart.py [OUT.svg]      # default: results/forward-back.svg
"""
import json
import sys

RUNS = {
    "Alice": ("alice29", "circle", ["mask-n4", "mask-n5", "mask"]),
    "book1": ("book1", "square", ["mask-n4", "mask-n5"]),
}
W, H = 760, 450
L, R, T, B = 70, 30, 92, 62           # plot margins
X0, X1, Y0, Y1 = 1.4, 2.4, 0, 9       # bits per byte


def load():
    out = {}
    for label, (book, shape, files) in RUNS.items():
        pts = []
        for f in files:
            d = json.load(open(f"results/v2/{book}/SmolLM2-135M.{f}.json"))
            (n, r), = d["runs"].items()
            pts.append((int(n), r["forward_bits"] / d["bytes"], r["back_bits"] / d["bytes"]))
        ppmd = min(v for k, v in d["classic_bits"].items() if k.startswith("PPMd")) / d["bytes"]
        out[label] = (shape, sorted(pts), ppmd)
    return out


def sx(x):
    return L + (x - X0) / (X1 - X0) * (W - L - R)


def sy(y):
    return H - B - (y - Y0) / (Y1 - Y0) * (H - T - B)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/forward-back.svg"
    data = load()
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'role="img" aria-labelledby="t d">',
         "<title id=\"t\">Sender's bits against bits sent back, lossless, SmolLM2-135M receiver</title>",
         '<desc id="d">' + "; ".join(
             f"{k}: " + ", ".join(f"{n} bits: {x:.2f} forward, {y:.2f} back" for n, x, y in pts)
             + f"; PPMd {p:.2f}" for k, (_, pts, p) in data.items()) + " (bits per byte)</desc>",
         """<style>
  svg { --surface: #ffffff; --text: #191919; --text2: #666666; --grid: #e6e6e6; --axis: #b3b3b3;
        --s1: #257de0; --s2: #f47230; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  @media (prefers-color-scheme: dark) {
    svg { --surface: #191919; --text: #efefef; --text2: #9c9c9c; --grid: #2e2e2e; --axis: #555555;
          --s1: #338ced; --s2: #e76624; }
  }
  .bg { fill: var(--surface); }
  .title { fill: var(--text); font-size: 16px; font-weight: 600; }
  .sub, .tick, .note { fill: var(--text2); font-size: 12px; }
  .axl { fill: var(--text2); font-size: 12.5px; }
  .lab { fill: var(--text); font-size: 12.5px; }
  .ser { fill: var(--text); font-size: 13px; font-weight: 600; }
  .grid { stroke: var(--grid); stroke-width: 1; }
  .axis { stroke: var(--axis); stroke-width: 1; }
  .c1 { stroke: var(--s1); } .c2 { stroke: var(--s2); }
  .f1 { fill: var(--s1); } .f2 { fill: var(--s2); }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
  .ppmd { stroke-width: 1.5; stroke-dasharray: 5 4; }
  .mark { stroke: var(--surface); stroke-width: 2; }
</style>""",
         f'<rect class="bg" width="{W}" height="{H}" rx="8"/>',
         f'<text class="title" x="{L - 50}" y="28">What the sender sends, and what it costs coming back</text>',
         f'<text class="sub" x="{L - 50}" y="48">Lossless, hash-only sender (no model), SmolLM2-135M receiver, '
         f'design 2. One point per hash size.</text>',
         f'<text class="sub" x="{L - 50}" y="64">Left of a book\'s dashed line, the sender sends less than PPMd, the best classic compressor here.</text>']
    # grid and axes
    for y in range(0, 10, 2):
        s.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>')
        s.append(f'<text class="tick" x="{L - 10}" y="{sy(y) + 4:.1f}" text-anchor="end">{y}</text>')
    for i in range(6):
        x = 1.4 + 0.2 * i
        s.append(f'<text class="tick" x="{sx(x):.1f}" y="{H - B + 18}" text-anchor="middle">{x:.1f}</text>')
    s.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    s.append(f'<text class="axl" x="{(L + W - R) / 2:.0f}" y="{H - 16}" text-anchor="middle">'
             f'sent by the sender, bits per byte of text (lower is better)</text>')
    s.append(f'<text class="axl" transform="translate(20 {(T + H - B) / 2:.0f}) rotate(-90)" '
             f'text-anchor="middle">sent back by the receiver, bits per byte</text>')
    # series
    for i, (label, (shape, pts, ppmd)) in enumerate(data.items(), 1):
        px = sx(ppmd)
        s.append(f'<line class="ppmd c{i}" x1="{px:.1f}" x2="{px:.1f}" y1="{T - 6}" y2="{sy(0):.1f}"/>')
        side = (px - 6, "end") if i == 1 else (px + 6, "start")      # labels on the outer sides
        s.append(f'<text class="note" x="{side[0]:.1f}" y="{T + 6}" text-anchor="{side[1]}">'
                 f'PPMd, {label}: {ppmd:.2f}</text>')
        path = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (_, x, y) in enumerate(pts))
        s.append(f'<path class="line c{i}" d="{path}"/>')
        for n, x, y in pts:
            cx, cy = sx(x), sy(y)
            if shape == "circle":
                s.append(f'<circle class="mark f{i}" cx="{cx:.1f}" cy="{cy:.1f}" r="5.5"/>')
            else:
                s.append(f'<rect class="mark f{i}" x="{cx - 5.5:.1f}" y="{cy - 5.5:.1f}" width="11" height="11" rx="1.5"/>')
            s.append(f'<text class="lab" x="{cx + 11:.1f}" y="{cy + 4:.1f}">{n} bits</text>')
        n, x, y = pts[0]
        s.append(f'<text class="ser" x="{sx(x) - 12:.1f}" y="{sy(y) - 12:.1f}" text-anchor="end">{label}</text>')
    # legend
    lx, ly = L + 24, sy(1.6)
    s.append(f'<circle class="mark f1" cx="{lx}" cy="{ly}" r="5.5"/>'
             f'<text class="lab" x="{lx + 12}" y="{ly + 4}">Alice (alice29)</text>')
    s.append(f'<rect class="mark f2" x="{lx - 5.5}" y="{ly + 16.5}" width="11" height="11" rx="1.5"/>'
             f'<text class="lab" x="{lx + 12}" y="{ly + 26}">book1 (Calgary)</text>')
    s.append("</svg>")
    open(out, "w").write("\n".join(s) + "\n")
    print(f"wrote {out}")
    for k, (_, pts, p) in data.items():
        print(k, [(n, round(x, 3), round(y, 3)) for n, x, y in pts], "PPMd", round(p, 3))


if __name__ == "__main__":
    main()
