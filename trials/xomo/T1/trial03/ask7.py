import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append((i, 1 if h[-1] == "+" else -1))
        else:
            inputs.append((i, h[0].isupper()))
    return inputs, goals


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def build_features(rows, inputs):
    stats = {}
    for i, isnum in inputs:
        if isnum:
            vals = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
            if vals:
                stats[i] = (min(vals), max(vals))
            else:
                stats[i] = (0, 1)
    feats = []
    for r in rows:
        f = []
        for i, isnum in inputs:
            v = r[i] if i < len(r) else "?"
            if isnum:
                x = num(v)
                lo, hi = stats[i]
                f.append(None if x is None else (x - lo) / (hi - lo) if hi > lo else 0.0)
            else:
                f.append(None if v == "?" else v)
        feats.append(f)
    return feats


def dist(a, b):
    s = 0.0
    n = 0
    for x, y in zip(a, b):
        if x is None or y is None:
            s += 0.25
        elif isinstance(x, str) or isinstance(y, str):
            s += 0.0 if x == y else 1.0
        else:
            s += (x - y) ** 2
        n += 1
    return (s / max(n, 1)) ** 0.5


def goal_values(row, goals):
    out = []
    for i, d in goals:
        x = num(row[i]) if i < len(row) else None
        if x is None:
            return None
        out.append(x * (-d))  # lower is better after this transform
    return out


def scores(labelled, rows, goals):
    vals = {k: goal_values(rows[k], goals) for k in labelled}
    vals = {k: v for k, v in vals.items() if v is not None}
    if not vals:
        return {}
    m = len(goals)
    lo = [min(v[j] for v in vals.values()) for j in range(m)]
    hi = [max(v[j] for v in vals.values()) for j in range(m)]
    res = {}
    for k, v in vals.items():
        res[k] = sum(((v[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0)
                     for j in range(m)) / m
    return res


def predict(k, sc, feats, kn=3):
    ds = sorted((dist(feats[k], feats[j]), j) for j in sc)[:kn]
    w = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(wi * sc[j] for wi, (_, j) in zip(w, ds)) / sum(w)


def solve(path, subset=None):
    header, rows = load(path)
    inputs, goals = roles(header)
    feats = build_features(rows, inputs)
    cand = list(range(len(rows)))
    if subset:
        cand = [c for c in subset if 0 <= c < len(rows)]
    budget = 12
    labelled = []
    if not cand:
        return rows, [], []
    # farthest-first initial sample
    n = len(feats[0]) if feats else 1
    cen = [0.0] * n
    for c in cand:
        for j, x in enumerate(feats[c]):
            if isinstance(x, float):
                cen[j] += x / len(cand)
    start = min(cand, key=lambda c: dist(feats[c], [v for v in cen]))
    labelled.append(start)
    init = min(6, budget, len(cand))
    while len(labelled) < init:
        best = max((c for c in cand if c not in labelled),
                   key=lambda c: min(dist(feats[c], feats[l]) for l in labelled))
        labelled.append(best)
    # exploit
    while len(labelled) < min(budget, len(cand)):
        sc = scores(labelled, rows, goals)
        rest = [c for c in cand if c not in labelled]
        if not sc:
            nxt = rest[0]
        else:
            nxt = min(rest, key=lambda c: predict(c, sc, feats))
        labelled.append(nxt)
    sc = scores(labelled, rows, goals)
    ranked = {}
    for c in cand:
        if c in sc:
            ranked[c] = sc[c]
        elif sc:
            ranked[c] = predict(c, sc, feats)
        else:
            ranked[c] = 0.0
    picks = sorted(cand, key=lambda c: ranked[c])[:12]
    return rows, labelled, picks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    subset.append(int(t))
                except ValueError:
                    pass
    rows, labelled, picks = solve(sys.argv[1], subset)
    print("Recommended plans to send for full cost review (best first): "
          + ", ".join(map(str, picks)))
    print("Goals were examined for %d plans only." % len(labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
