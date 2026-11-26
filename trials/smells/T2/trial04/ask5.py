import sys
import json
import bisect
import math

from ask1 import load, num
from ask2 import feature_columns, GOALS


def fmt(x):
    return int(x) if float(x).is_integer() else round(x, 4)


def analyse(path):
    header, rows = load(path)
    col = {h: i for i, h in enumerate(header)}
    gidx = [col[g] for g in GOALS if g in col]
    y = []
    for r in rows:
        s = 0
        for gi in gidx:
            v = num(r[gi]) if gi < len(r) else None
            if v:
                s = 1
        y.append(s)
    n_all = len(rows)
    base = sum(y) / n_all if n_all else 0.0
    minsup = max(5, int(0.05 * n_all))
    results = []
    for c in feature_columns(header):
        pairs = sorted((num(r[c]), y[k]) for k, r in enumerate(rows)
                       if c < len(r) and num(r[c]) is not None)
        if len(pairs) < minsup:
            continue
        vals = [p[0] for p in pairs]
        pref = [0]
        for _, t in pairs:
            pref.append(pref[-1] + t)
        distinct = sorted(set(vals))
        if len(distinct) > 30:
            cuts = sorted(set(distinct[min(len(distinct) - 1, int(i * len(distinct) / 20))]
                              for i in range(21)) | {distinct[-1]})
        else:
            cuts = distinct
        best = None
        for a in cuts:
            for b in cuts:
                if b < a:
                    continue
                lo = bisect.bisect_left(vals, a)
                hi = bisect.bisect_right(vals, b)
                n = hi - lo
                if n < minsup or n == len(vals):
                    continue
                rate = (pref[hi] - pref[lo]) / n
                lift = rate - base
                if lift <= 0:
                    continue
                score = lift * math.sqrt(n)
                if best is None or score > best[0]:
                    best = (score, a, b, rate, n)
        if best:
            results.append((best[0], header[c], best[1], best[2], best[3], best[4]))
    results.sort(key=lambda t: -t[0])
    return base, results[:6]


def main():
    base, top = analyse(sys.argv[1])
    print(f"Share of methods with a smell (LM or FE): {base:.3f}")
    print("Metric ranges most associated with smelly methods:")
    factors = []
    for score, name, a, b, rate, n in top:
        if a == b:
            print(f"  {name} = {fmt(a)}: smell rate {rate:.3f} (n={n})")
            factors.append({"column": name, "value": fmt(a)})
        else:
            print(f"  {name} in [{fmt(a)}, {fmt(b)}]: smell rate {rate:.3f} (n={n})")
            factors.append({"column": name, "lo": fmt(a), "hi": fmt(b)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
