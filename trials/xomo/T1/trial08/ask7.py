import csv, sys, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def prep(header, rows):
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append((i, h[-1] == "+", h[0].isupper()))
        else:
            xs.append((i, h[0].isupper()))
    # normalise x columns
    rng = {}
    for i, num in xs:
        if num:
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[i]))
                except (ValueError, IndexError):
                    pass
            if vals:
                rng[i] = (min(vals), max(vals))
    feats = []
    for r in rows:
        v = []
        for i, num in xs:
            s = r[i].strip() if i < len(r) else "?"
            if s == "?" or s == "":
                v.append(None)
            elif num:
                try:
                    lo, hi = rng[i]
                    v.append((float(s) - lo) / (hi - lo) if hi > lo else 0.0)
                except (ValueError, KeyError):
                    v.append(None)
            else:
                v.append(s)
        feats.append(v)
    return feats, goals


def dist(a, b):
    t = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            t += 0.25
        elif isinstance(x, str) or isinstance(y, str):
            t += 0.0 if x == y else 1.0
        else:
            t += (x - y) ** 2
    return math.sqrt(t)


def goal_vals(row, goals):
    out = []
    for i, mx, num in goals:
        try:
            v = float(row[i])
        except (ValueError, IndexError):
            v = None
        out.append(v)
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    feats, goals = prep(header, rows)
    budget = min(12, n)
    labelled = {}

    def look(k):
        labelled[k] = goal_vals(rows[k], goals)

    def scores():
        cols = list(zip(*labelled.values()))
        bounds = []
        for c in cols:
            c = [v for v in c if v is not None]
            bounds.append((min(c), max(c)) if c else (0, 1))
        res = {}
        for k, g in labelled.items():
            t, m = 0.0, 0
            for (v, (lo, hi)), (_, mx, _n) in zip(zip(g, bounds), goals):
                if v is None:
                    t += 1.0
                else:
                    d = (v - lo) / (hi - lo) if hi > lo else 0.0
                    t += (1 - d) if mx else d
                m += 1
            res[k] = t / max(m, 1)
        return res

    if n == 0:
        print("No rows")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # farthest-first initial sample
    init = min(5, budget)
    look(0)
    while len(labelled) < init:
        best, bd = None, -1
        for k in range(n):
            if k in labelled:
                continue
            d = min(dist(feats[k], feats[j]) for j in labelled)
            if d > bd:
                best, bd = k, d
        look(best)

    def predict(sc):
        pred = {}
        for k in range(n):
            if k in labelled:
                continue
            ds = sorted((dist(feats[k], feats[j]), j) for j in labelled)[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            pred[k] = sum(wi * sc[j] for wi, (_, j) in zip(w, ds)) / sum(w)
        return pred

    while len(labelled) < budget:
        sc = scores()
        pred = predict(sc)
        if not pred:
            break
        look(min(pred, key=pred.get))

    sc = scores()
    pred = predict(sc)
    combined = dict(pred)
    combined.update(sc)
    picks = sorted(combined, key=combined.get)[:12]
    # best actual labelled first among picks is already by score
    print("Labelled %d plans; recommended review list (best first):" % len(labelled))
    for k in picks:
        tag = "measured" if k in labelled else "predicted"
        print("row %d  score %.3f (%s)" % (k, combined[k], tag))
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
