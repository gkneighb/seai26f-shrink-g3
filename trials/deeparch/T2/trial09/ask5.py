import sys
import json
import math
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def groups_for(vals):
    """vals: list of (x, y). Return list of (descriptor, [y...])."""
    xs = sorted(set(x for x, _ in vals))
    out = []
    if len(xs) <= 8:
        for u in xs:
            out.append((("value", u), [y for x, y in vals if x == u]))
        return out
    s = sorted(x for x, _ in vals)
    n = len(s)
    cuts = sorted(set(s[n * j // 4] for j in range(1, 4)))
    bins = [[] for _ in range(len(cuts) + 1)]
    for x, y in vals:
        b = sum(1 for c in cuts if x >= c)
        bins[b].append((x, y))
    for b in bins:
        if b:
            out.append((("range", min(x for x, _ in b), max(x for x, _ in b)),
                        [y for _, y in b]))
    return out


def num(v):
    return int(v) if float(v).is_integer() else v


def run(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    idx = []
    ys = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_num(r[gi]) if gi < len(r) else None
        if g is None:
            continue
        idx.append(i)
        ys.append(g)
    if len(ys) < 8:
        print("Not enough data.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    mu = statistics.mean(ys)
    sd = statistics.pstdev(ys)
    q3 = statistics.quantiles(ys, n=4)[2]
    exp_n = sum(1 for y in ys if y >= q3)
    print(f"{len(ys)} runs; mean bill {mu:.4g}; expensive = bill >= {q3:.4g} ({exp_n} runs)")
    if sd == 0:
        print("All bills equal; nothing to explain.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    cands = []
    for k, h in enumerate(header):
        if k == gi:
            continue
        vals = []
        for i, y in zip(idx, ys):
            if k < len(rows[i]):
                x = to_num(rows[i][k])
                if x is not None:
                    vals.append((x, y))
        if len(vals) < 8:
            continue
        best = None
        for desc, gy in groups_for(vals):
            n = len(gy)
            if n < 5 or n > 0.8 * len(vals):
                continue
            z = (statistics.mean(gy) - mu) / (sd / math.sqrt(n))
            if best is None or z > best[0]:
                best = (z, desc, n, statistics.mean(gy),
                        sum(1 for y in gy if y >= q3) / n)
        if best and best[0] > 2:
            cands.append((best, h))
    cands.sort(key=lambda t: -t[0][0])
    factors = []
    print("Knobs most associated with expensive runs:")
    for (z, desc, n, m, fr), h in cands[:6]:
        if desc[0] == "value":
            f = {"column": h, "value": num(desc[1])}
            d = f"{h} = {num(desc[1])}"
        else:
            f = {"column": h, "lo": num(desc[1]), "hi": num(desc[2])}
            d = f"{h} in [{num(desc[1])}, {num(desc[2])}]"
        factors.append(f)
        print(f"  {d}: n={n}, mean bill {m:.4g} (overall {mu:.4g}), "
              f"{fr*100:.0f}% of these are expensive, z={z:.1f}")
    if not factors:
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
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
