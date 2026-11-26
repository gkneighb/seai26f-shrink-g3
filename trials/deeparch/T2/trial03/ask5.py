import json
import math
import sys

from ask1 import load
from ask2 import to_float

GOAL = "Aws-theano-"
NBINS = 5
MIN_N = 3


def parse_subset(args):
    if not args:
        return None
    s = set()
    for a in args:
        for p in a.replace(",", " ").split():
            try:
                s.add(int(p))
            except ValueError:
                pass
    return s


def mean_var(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return m, v


def welch(inside, outside):
    if len(inside) < MIN_N or len(outside) < MIN_N:
        return None
    mi, vi = mean_var(inside)
    mo, vo = mean_var(outside)
    se = math.sqrt(vi / len(inside) + vo / len(outside)) or 1e-12
    return (mi - mo) / se, mi, mo


def candidates(vals):
    """vals: list of (x, bill) numeric. Yield (lo, hi) ranges."""
    xs = sorted(set(x for x, _ in vals))
    if len(xs) < 2:
        return
    if len(xs) <= NBINS:
        groups = [[x] for x in xs]
    else:
        groups = []
        per = len(xs) / NBINS
        for b in range(NBINS):
            g = xs[int(round(b * per)):int(round((b + 1) * per))]
            if g:
                groups.append(g)
    for a in range(len(groups)):
        for b in range(a, len(groups)):
            if a == 0 and b == len(groups) - 1:
                continue
            yield groups[a][0], groups[b][-1]


def analyse(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    data = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r) or r[gi].strip() in ("?", ""):
            continue
        v = to_float(r[gi])
        if v is None:
            continue
        data.append((i, v))
    results = []
    if len(data) < 2 * MIN_N:
        return results, len(data), header, rows, gi
    for j, h in enumerate(header):
        if j == gi or h.endswith("X"):
            continue
        pairs = []
        cats = []
        for i, v in data:
            if j >= len(rows[i]):
                continue
            s = rows[i][j].strip()
            if s in ("?", ""):
                continue
            x = to_float(s)
            if x is not None:
                pairs.append((x, v))
            else:
                cats.append((s, v))
        best = None
        if pairs and len(pairs) >= len(cats):
            for lo, hi in candidates(pairs):
                ins = [v for x, v in pairs if lo <= x <= hi]
                out = [v for x, v in pairs if not (lo <= x <= hi)]
                w = welch(ins, out)
                if w and w[0] > 0 and (best is None or w[0] > best[0]):
                    best = (w[0], lo, hi, w[1], w[2], len(ins))
            if best:
                z, lo, hi, mi, mo, n = best
                if lo == hi:
                    f = {"column": h, "value": lo}
                else:
                    f = {"column": h, "lo": lo, "hi": hi}
                results.append((z, f, mi, mo, n))
        elif cats:
            for c in set(s for s, _ in cats):
                ins = [v for s, v in cats if s == c]
                out = [v for s, v in cats if s != c]
                w = welch(ins, out)
                if w and w[0] > 0 and (best is None or w[0] > best[0]):
                    best = (w[0], c, w[1], w[2], len(ins))
            if best:
                z, c, mi, mo, n = best
                results.append((z, {"column": h, "value": c}, mi, mo, n))
    results.sort(key=lambda t: -t[0])
    return results, len(data), header, rows, gi


def main(argv):
    subset = parse_subset(argv[2:])
    results, n, header, rows, gi = analyse(argv[1], subset)
    factors = []
    print(f"Analysed {n} runs with a known bill (lower is better).")
    if not results:
        print("Not enough data to tell which knobs drive the bill.")
    else:
        print("Settings associated with higher bills (strongest first):")
        for z, f, mi, mo, cnt in results[:6]:
            if z < 2:
                continue
            if "value" in f:
                desc = f"{f['column']} = {f['value']}"
            else:
                desc = f"{f['column']} in [{f['lo']}, {f['hi']}]"
            print(f"  {desc}: {cnt} runs, mean bill {mi:.6g} vs {mo:.6g} elsewhere (t={z:.1f})")
            factors.append(f)
        if not factors:
            print("No setting stands out clearly.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv)
