import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def build(header, rows):
    feats, goals = [], []
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name[-1] in "+-":
            goals.append(j)
        else:
            feats.append(j)
    cols = []
    for j in feats:
        vals = [r[j].strip() if j < len(r) else "?" for r in rows]
        numeric = header[j][0].isupper()
        if numeric:
            nums = []
            for v in vals:
                try:
                    nums.append(float(v))
                except ValueError:
                    nums.append(None)
            known = [x for x in nums if x is not None]
            if not known:
                continue
            lo, hi = min(known), max(known)
            if hi == lo:
                continue
            cols.append(("n", [None if x is None else (x - lo) / (hi - lo) for x in nums]))
        else:
            cols.append(("s", [None if v == "?" else v for v in vals]))
    return cols, goals


def dist(cols, a, b):
    t = 0.0
    for kind, v in cols:
        x, y = v[a], v[b]
        if x is None or y is None:
            t += 0.5
        elif kind == "n":
            t += abs(x - y)
        else:
            t += 0.0 if x == y else 1.0
    return t / max(1, len(cols))


def main():
    header, rows = load(sys.argv[1])
    n = len(rows)
    cols, goals = build(header, rows)
    budget = min(12, n)
    raw = {}

    def label(i):
        g = []
        for j in goals:
            try:
                g.append(float(rows[i][j]))
            except (ValueError, IndexError):
                g.append(float("inf"))
        raw[i] = g

    def scores():
        ids = list(raw)
        k = len(goals)
        lo = [min(raw[i][c] for i in ids) for c in range(k)]
        hi = [max(raw[i][c] for i in ids) for c in range(k)]
        out = {}
        for i in ids:
            s = 0.0
            for c in range(k):
                s += 0 if hi[c] == lo[c] else (raw[i][c] - lo[c]) / (hi[c] - lo[c])
            out[i] = s / max(1, k)
        return out

    if n == 0:
        print("No data")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # initial: farthest-first, starting from the most central row
    cen = min(range(n), key=lambda i: sum(dist(cols, i, j) for j in range(0, n, max(1, n // 50))))
    label(cen)
    mind = [dist(cols, i, cen) for i in range(n)]
    init = min(6, budget)
    while len(raw) < init:
        nxt = max((i for i in range(n) if i not in raw), key=lambda i: mind[i])
        label(nxt)
        for i in range(n):
            d = dist(cols, i, nxt)
            if d < mind[i]:
                mind[i] = d
    # exploit with surrogate
    while len(raw) < budget:
        sc = scores()
        best, bv = None, None
        for i in range(n):
            if i in raw:
                continue
            ds = sorted((dist(cols, i, j), j) for j in raw)[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            pred = sum(wi * sc[j] for wi, (_, j) in zip(w, ds)) / sum(w)
            v = pred - 0.3 * ds[0][0]
            if bv is None or v < bv:
                best, bv = i, v
        label(best)

    sc = scores()
    picks = sorted(raw, key=lambda i: sc[i])
    print("Recommended plans for review (best first), rows numbered from 0:")
    for i in picks:
        print(f"row {i}: goals {dict(zip([header[j] for j in goals], raw[i]))} score {sc[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": sorted(raw), "picks": picks}))


if __name__ == "__main__":
    main()
