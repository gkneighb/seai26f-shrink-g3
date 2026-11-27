import sys
import json

from ask1 import load
from ask2 import to_num, GOALS


def smelly(r):
    vals = [to_num(r.get(g)) for g in GOALS]
    if all(v is None for v in vals):
        return None
    return 1 if any(v for v in vals if v) else 0


def best_for_col(xs, ys, base):
    uniq = sorted(set(xs))
    if len(uniq) < 2:
        return None
    if len(uniq) > 40:
        cuts = sorted(set(uniq[int(i * (len(uniq) - 1) / 39)] for i in range(40)))
    else:
        cuts = uniq
    cands = []
    if len(uniq) <= 3:
        for v in uniq:
            cands.append((v, v))
    for t in cuts:
        cands.append((t, uniq[-1]))
        cands.append((uniq[0], t))
    best = None
    for lo, hi in cands:
        n = k = 0
        for x, y in zip(xs, ys):
            if lo <= x <= hi:
                n += 1
                k += y
        if n < 5 or n == len(xs):
            continue
        p = k / n
        if p <= base:
            continue
        sc = (p - base) * (n ** 0.5)
        if best is None or sc > best[0]:
            best = (sc, lo, hi, p, n)
    return best


def analyze(rows):
    lab = [smelly(r) for r in rows]
    idx = [i for i, l in enumerate(lab) if l is not None]
    if not idx:
        return []
    base = sum(lab[i] for i in idx) / len(idx)
    cols = [c for c in rows[0].keys()
            if c and c not in GOALS and c[-1] not in "X+-" and c[0].isupper()]
    res = []
    for c in cols:
        xs, ys = [], []
        for i in idx:
            v = to_num(rows[i].get(c))
            if v is not None:
                xs.append(v)
                ys.append(lab[i])
        if not xs:
            continue
        b = best_for_col(xs, ys, base)
        if b:
            res.append((b[0], c, b[1], b[2], b[3], b[4]))
    res.sort(key=lambda t: -t[0])
    return res[:6], base


def fmt(x):
    return int(x) if x == int(x) else x


def main():
    rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    out = analyze(rows)
    if not out:
        print("No labelled data.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    top, base = out
    print(f"Base rate of smelly methods (long method or feature envy): {base:.3f}")
    print("Metric ranges most associated with smelly methods:")
    factors = []
    for sc, c, lo, hi, p, n in top:
        print(f"  {c} in [{fmt(lo)}, {fmt(hi)}]: smell rate {p:.3f} over {n} methods")
        if lo == hi:
            factors.append({"column": c, "value": fmt(lo)})
        else:
            factors.append({"column": c, "lo": fmt(lo), "hi": fmt(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
