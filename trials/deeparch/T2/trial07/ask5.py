import sys
import json
import math

from ask1 import load, to_num
from ask2 import build
from ask3 import mann_whitney_p, mean, median


def candidates(vals):
    d = sorted(set(vals))
    if len(d) <= 12:
        pts = d
    else:
        s = sorted(vals)
        n = len(s)
        pts = sorted(set(s[min(n - 1, n * q // 12)] for q in range(13)) | {d[0], d[-1]})
    out = []
    for i in range(len(pts)):
        for j in range(i, len(pts)):
            if i == 0 and j == len(pts) - 1:
                continue
            out.append((pts[i], pts[j]))
    return out


def analyze(path):
    header, rows, gi, fidx = build(path)
    data = []
    for r in rows:
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            data.append((r, y))
    ys = sorted(y for _, y in data)
    n = len(ys)
    if n < 8:
        print("Not enough data.")
        return []
    q3 = ys[(3 * n) // 4]
    print(f"Runs with bill: {n}; expensive = bill >= {q3:.4f} (top quarter); "
          f"median bill {median(ys):.4f}")
    results = []
    for j in fidx:
        pairs = []
        for r, y in data:
            v = to_num(r[j]) if j < len(r) else None
            if v is not None:
                pairs.append((v, y))
        if len(pairs) < 8:
            continue
        vals = [v for v, _ in pairs]
        best = None
        for lo, hi in candidates(vals):
            a = [y for v, y in pairs if lo <= v <= hi]
            b = [y for v, y in pairs if not (lo <= v <= hi)]
            if len(a) < 5 or len(b) < 5:
                continue
            if mean(a) <= mean(b):
                continue
            p = mann_whitney_p(a, b)
            score = (p, -(mean(a) - mean(b)))
            if best is None or score < best[0]:
                best = (score, lo, hi, a, b)
        if best is None:
            continue
        (p, _), lo, hi, a, b = best
        exp_in = sum(1 for y in a if y >= q3) / len(a)
        results.append((p, header[j], lo, hi, len(a), mean(a), mean(b), exp_in))
    results.sort(key=lambda t: t[0])
    factors = []
    print("Knobs associated with expensive runs (most significant first):")
    for p, name, lo, hi, na, ma, mb, ei in results:
        if p >= 0.01 or len(factors) >= 6:
            continue
        rng = f"{lo:g}" if lo == hi else f"{lo:g}..{hi:g}"
        print(f"  {name} in {rng}: n={na}, mean bill {ma:.4f} vs {mb:.4f} elsewhere, "
              f"{ei*100:.0f}% of these are expensive (p={p:.3g})")
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    if not factors:
        print("  No knob shows a clear link to expensive runs.")
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    f = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"factors": f}))


if __name__ == "__main__":
    main()
