import sys
import json
import math
from ask1 import load
from ask2 import to_float, GOAL


def tstat(inn, out):
    if len(inn) < 5 or len(out) < 5:
        return -1e9
    def mv(a):
        m = sum(a) / len(a)
        v = sum((x - m) ** 2 for x in a) / (len(a) - 1)
        return m, v
    m1, v1 = mv(inn)
    m2, v2 = mv(out)
    se = math.sqrt(v1 / len(inn) + v2 / len(out))
    if se <= 0:
        return 0.0
    return (m1 - m2) / se


def candidates(pairs, numeric):
    """pairs: list of (x, y). yields (score, spec, n, mean_in)."""
    res = []
    xs = sorted(set(x for x, _ in pairs))
    if len(xs) < 2:
        return res
    if not numeric or len(xs) <= 8:
        for v in xs:
            inn = [y for x, y in pairs if x == v]
            out = [y for x, y in pairs if x != v]
            res.append((tstat(inn, out), ("value", v), len(inn),
                        sum(inn) / len(inn) if inn else 0))
        return res
    nb = 8
    edges = [xs[int(i * len(xs) / nb)] for i in range(nb)]
    edges = sorted(set(edges))
    ub = len(edges)
    for a in range(ub):
        for b in range(a, min(ub, a + 3)):
            lo = edges[a]
            nxt = edges[b + 1] if b + 1 < ub else None
            inn, out = [], []
            hi = None
            for x, y in pairs:
                if x >= lo and (nxt is None or x < nxt):
                    inn.append(y)
                    hi = x if hi is None or x > hi else hi
                else:
                    out.append(y)
            if not inn:
                continue
            res.append((tstat(inn, out), ("range", lo, hi), len(inn),
                        sum(inn) / len(inn)))
    return res


def analyse(header, rows):
    goal = header.index(GOAL)
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    ys = {}
    for n, r in enumerate(rows):
        if len(r) > goal:
            y = to_float(r[goal])
            if y is not None:
                ys[n] = y
    overall = sum(ys.values()) / len(ys) if ys else float("nan")
    best = []
    for i in feats:
        raw = []
        for n, y in ys.items():
            if i < len(rows[n]):
                s = rows[n][i].strip()
                if s and s != "?":
                    raw.append((s, y))
        if not raw:
            continue
        numeric = header[i][:1].isupper() or all(to_float(s) is not None for s, _ in raw)
        if numeric:
            pairs = [(to_float(s), y) for s, y in raw if to_float(s) is not None]
        else:
            pairs = raw
        cands = candidates(pairs, numeric)
        if not cands:
            continue
        c = max(cands, key=lambda t: t[0])
        if c[0] > 0:
            best.append((c[0], header[i], c[1], c[2], c[3]))
    best.sort(key=lambda t: -t[0])
    return overall, best[:6]


def main():
    header, rows = load(sys.argv[1])
    overall, top = analyse(header, rows)
    print(f"Overall mean bill: {overall:.4f}")
    print("Settings most associated with expensive runs (higher bill):")
    factors = []
    for score, col, spec, n, m in top:
        if spec[0] == "value":
            v = spec[1]
            if isinstance(v, float) and v == int(v):
                v = int(v)
            desc = f"{col} = {v}"
            factors.append({"column": col, "value": v})
        else:
            lo, hi = spec[1], spec[2]
            desc = f"{col} in [{lo}, {hi}]"
            factors.append({"column": col, "lo": lo, "hi": hi})
        print(f"{desc}: n={n}, mean bill={m:.4f}, t={score:.2f}")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
