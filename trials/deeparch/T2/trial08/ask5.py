import json
import math
import sys

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols


def candidates(vals):
    """vals: list of numbers. Yield (spec, predicate)."""
    distinct = sorted(set(vals))
    if len(distinct) <= 8:
        for d in distinct:
            yield {"value": d}, (lambda v, d=d: v == d)
        return
    sv = sorted(vals)
    n = len(sv)
    edges = sorted(set(sv[min(n - 1, (n * k) // 8)] for k in range(8)) | {sv[-1]})
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            lo, hi = edges[i], edges[j]
            if lo == edges[0] and hi == edges[-1]:
                continue
            yield {"lo": lo, "hi": hi}, (lambda v, lo=lo, hi=hi: lo <= v <= hi)


def analyse(header, rows):
    goals = goal_cols(header)
    g = goals[0]
    feats = feature_cols(header, goals)
    data = []
    for r in rows:
        if len(r) <= g:
            continue
        y = to_num(r[g])
        if y is None:
            continue
        data.append((r, y))
    if len(data) < 8:
        return []
    ys = sorted(y for _, y in data)
    thr = ys[int(0.75 * (len(ys) - 1))]
    exp = [y > thr or (y >= thr and thr > ys[0]) for _, y in data]
    base = sum(exp) / len(exp)
    if base <= 0 or base >= 1:
        return []
    mean_all = sum(ys) / len(ys)
    print(f"{len(data)} runs; 'expensive' = bill >= {thr:.4g} "
          f"(top quarter); overall mean bill {mean_all:.4g}")
    results = []
    for c in feats:
        pairs = []
        for k, (r, y) in enumerate(data):
            v = to_num(r[c]) if c < len(r) else None
            if v is not None:
                pairs.append((v, exp[k], y))
        if len(pairs) < 8:
            continue
        best = None
        minn = max(5, int(0.05 * len(pairs)))
        for spec, pred in candidates([p[0] for p in pairs]):
            sel = [p for p in pairs if pred(p[0])]
            n = len(sel)
            if n < minn or n == len(pairs):
                continue
            p = sum(1 for s in sel if s[1]) / n
            z = (p - base) / math.sqrt(base * (1 - base) / n)
            if best is None or z > best[0]:
                best = (z, spec, n, p, sum(s[2] for s in sel) / n)
        if best and best[0] >= 2.5:
            results.append((best, header[c]))
    results.sort(key=lambda t: -t[0][0])
    results = results[:6]
    factors = []
    print("Knob settings most associated with expensive runs:")
    for (z, spec, n, p, m), name in results:
        d = {"column": name}
        d.update(spec)
        factors.append(d)
        if "value" in spec:
            desc = f"{name} = {spec['value']:g}"
        else:
            desc = f"{name} in [{spec['lo']:g}, {spec['hi']:g}]"
        print(f"  {desc}: {n} runs, {p*100:.0f}% expensive "
              f"(vs {base*100:.0f}% overall), mean bill {m:.4g}, z={z:.1f}")
    if not factors:
        print("  no single knob clearly explains the expensive runs")
    return factors


def main():
    header, rows = load(sys.argv[1])
    factors = analyse(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
