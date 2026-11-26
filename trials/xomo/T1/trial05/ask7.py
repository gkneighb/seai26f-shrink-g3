import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def setup(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, -1 if h.endswith("-") else 1))
        elif h != "DATA" or True:
            feats.append(i)
    return feats, goals


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    feats, goals = setup(header)
    n = len(rows)
    isnum = {i: header[i][:1].isupper() for i in feats}
    # drop DATA-like constant symbolic columns harmlessly; compute ranges
    rng = {}
    for i in feats:
        if isnum[i]:
            vals = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
            if vals:
                rng[i] = (min(vals), max(vals) or 1)
            else:
                rng[i] = (0, 1)

    def dist(a, b):
        s = 0.0
        for i in feats:
            x = rows[a][i] if i < len(rows[a]) else "?"
            y = rows[b][i] if i < len(rows[b]) else "?"
            if x.strip() == "?" or y.strip() == "?":
                s += 0.5
                continue
            if isnum[i]:
                p, q = num(x), num(y)
                if p is None or q is None:
                    s += 0.5
                    continue
                lo, hi = rng[i]
                span = (hi - lo) or 1
                s += ((p - q) / span) ** 2
            else:
                s += 0.0 if x == y else 1.0
        return s ** 0.5

    labels = {}

    def gvals(r):
        out = []
        for i, sign in goals:
            v = num(rows[r][i]) if i < len(rows[r]) else None
            out.append(v)
        return out

    def label(r):
        labels[r] = gvals(r)

    def scores():
        sc = {}
        k = len(goals)
        lo = [None] * k
        hi = [None] * k
        for g in labels.values():
            for j, v in enumerate(g):
                if v is None:
                    continue
                lo[j] = v if lo[j] is None else min(lo[j], v)
                hi[j] = v if hi[j] is None else max(hi[j], v)
        for r, g in labels.items():
            t, c = 0.0, 0
            for j, v in enumerate(g):
                if v is None:
                    continue
                span = (hi[j] - lo[j]) or 1
                x = (v - lo[j]) / span
                if goals[j][1] > 0:
                    x = 1 - x
                t += x
                c += 1
            sc[r] = t / c if c else 1.0
        return sc

    def predict(sc):
        pred = {}
        for r in range(n):
            if r in sc:
                continue
            ds = sorted((dist(r, l), l) for l in sc)[:3]
            w = [1 / (d * d + 1e-6) for d, _ in ds]
            pred[r] = sum(wi * sc[l] for wi, (_, l) in zip(w, ds)) / sum(w)
        return pred

    if n == 0:
        print("No data.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # Phase 1: diverse sample via farthest-first
    budget = min(12, n)
    init = min(6, budget)
    first = 0
    label(first)
    mind = [dist(first, r) for r in range(n)]
    while len(labels) < init:
        c = max((r for r in range(n) if r not in labels), key=lambda r: mind[r])
        label(c)
        for r in range(n):
            mind[r] = min(mind[r], dist(c, r))

    # Phase 2: label the best predicted
    while len(labels) < budget:
        sc = scores()
        pred = predict(sc)
        if not pred:
            break
        c = min(pred, key=lambda r: pred[r])
        label(c)

    sc = scores()
    pred = predict(sc)
    allsc = dict(pred)
    allsc.update(sc)
    picks = sorted(allsc, key=lambda r: allsc[r])[:12]

    print("Recommended plans to send for full cost review (best first), row numbers from 0:")
    for r in picks:
        tag = "evaluated" if r in labels else "predicted"
        print(f"  row {r}: score {allsc[r]:.3f} ({tag})")
    print(f"Goals were inspected for {len(labels)} rows only.")
    print("RESULT " + json.dumps({"labelled": sorted(labels), "picks": picks}))


if __name__ == "__main__":
    main()
