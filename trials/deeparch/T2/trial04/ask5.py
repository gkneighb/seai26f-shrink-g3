import sys
import json
import math
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def candidates(vals):
    uniq = sorted(set(vals))
    if len(uniq) > 12:
        s = sorted(vals)
        edges = sorted({s[min(len(s) - 1, int(i * len(s) / 12))] for i in range(12)} | {s[-1]})
        few = False
    else:
        edges = uniq
        few = True
    return uniq, edges, few


def analyze(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    data = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) <= gi:
            continue
        g = to_num(r[gi])
        if g is None:
            continue
        data.append((n, g, r))
    if len(data) < 8:
        print("Not enough rows to tell.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    bills = sorted(g for _, g, _ in data)
    thr = statistics.quantiles(bills, n=4)[2]
    exp = [g > thr for _, g, _ in data]
    N = len(data)
    p0 = sum(exp) / N
    if p0 <= 0 or p0 >= 1:
        print("Bills show no spread.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    med = statistics.median(bills)
    print(f"Expensive = bill above {thr:.4g} (top quarter, {sum(exp)} of {N} rows); overall median {med:.4g}")
    minn = max(5, int(0.05 * N))
    found = []
    for i, h in enumerate(header):
        if i == gi or i in ignore:
            continue
        xs = [to_num(r[i]) if i < len(r) else None for _, _, r in data]
        idx = [k for k, x in enumerate(xs) if x is not None]
        if len(idx) < N * 0.5:
            continue
        vals = [xs[k] for k in idx]
        uniq, edges, few = candidates(vals)
        if len(uniq) < 2:
            continue
        pm = sum(exp[k] for k in idx) / len(idx)
        best = None
        for a in range(len(edges)):
            for b in range(a, len(edges)):
                lo, hi = edges[a], edges[b]
                if lo <= uniq[0] and hi >= uniq[-1]:
                    continue
                grp = [k for k in idx if lo <= xs[k] <= hi]
                n = len(grp)
                if n < minn:
                    continue
                p = sum(exp[k] for k in grp) / n
                if p <= pm:
                    continue
                z = (p - pm) / math.sqrt(max(pm * (1 - pm), 1e-9) / n)
                if best is None or z > best[0]:
                    best = (z, lo, hi, n, p, statistics.median(data[k][1] for k in grp))
        if best and best[0] >= 2:
            found.append((best, h, few))
    found.sort(key=lambda t: -t[0][0])
    found = found[:6]
    factors = []
    print("Knob settings most associated with expensive runs (most important first):")
    for (z, lo, hi, n, p, m), h, few in found:
        if lo == hi:
            factors.append({"column": h, "value": lo})
            desc = f"{h} = {lo:g}"
        else:
            factors.append({"column": h, "lo": lo, "hi": hi})
            desc = f"{h} in [{lo:g}, {hi:g}]"
        print(f"  {desc}: {n} rows, {p:.0%} expensive (base {p0:.0%}), "
              f"median bill {m:.4g} ({m / med:.2f}x), z={z:.1f}")
    if not found:
        print("  No knob stands out clearly.")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
