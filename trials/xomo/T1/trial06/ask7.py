import csv, sys, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def roles(header):
    xs, ys = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            ys.append((i, 1 if h[-1] == "+" else -1))
        elif h[0].isupper():
            xs.append(i)
    return xs, ys


def dist(a, b):
    s, n = 0.0, 0
    for u, v in zip(a, b):
        if u is None or v is None:
            continue
        s += (u - v) ** 2
        n += 1
    return math.sqrt(s / n) if n else 1.0


def main(path):
    header, rows = load(path)
    xs, ys = roles(header)
    n = len(rows)
    raw = [[num(r[i]) if i < len(r) else None for i in xs] for r in rows]
    X = []
    cols = list(zip(*raw)) if raw else []
    rng = []
    for c in cols:
        v = [t for t in c if t is not None]
        rng.append((min(v), max(v)) if v else (0, 1))
    for r in raw:
        X.append([None if t is None else ((t - rng[j][0]) / (rng[j][1] - rng[j][0]) if rng[j][1] > rng[j][0] else 0.0)
                  for j, t in enumerate(r)])

    labelled = {}

    def label(i):
        labelled[i] = [num(rows[i][c]) if c < len(rows[i]) else None for c, _ in ys]

    def scores():
        idx = list(labelled)
        lo, hi = [], []
        for k in range(len(ys)):
            v = [labelled[i][k] for i in idx if labelled[i][k] is not None]
            lo.append(min(v) if v else 0)
            hi.append(max(v) if v else 1)
        out = {}
        for i in idx:
            s = 0.0
            for k, (_, sign) in enumerate(ys):
                v = labelled[i][k]
                if v is None:
                    z = 1.0
                else:
                    z = (v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                    if sign > 0:
                        z = 1 - z
                s += z * z
            out[i] = math.sqrt(s / max(1, len(ys)))
        return out

    budget = min(12, n)
    if n == 0:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    # initial: row closest to centroid, then farthest-first
    cen = [0.5] * len(xs)
    first = min(range(n), key=lambda i: dist(X[i], cen))
    label(first)
    init = min(4, budget)
    while len(labelled) < init:
        cand = [i for i in range(n) if i not in labelled]
        best = max(cand, key=lambda i: min(dist(X[i], X[j]) for j in labelled))
        label(best)
    # guided selection
    while len(labelled) < budget:
        sc = scores()
        cand = [i for i in range(n) if i not in labelled]
        best, bv = None, None
        for i in cand:
            ds = sorted((dist(X[i], X[j]), j) for j in labelled)[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            pred = sum(wi * sc[j] for wi, (_, j) in zip(w, ds)) / sum(w)
            v = pred - 0.5 * ds[0][0]
            if bv is None or v < bv:
                best, bv = i, v
        label(best)
    sc = scores()
    picks = sorted(labelled, key=lambda i: sc[i])
    print("Send these %d plans for full cost review (best first):" % len(picks))
    for i in picks:
        print("row %d  score %.3f" % (i, sc[i]))
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
