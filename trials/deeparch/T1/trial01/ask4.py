import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def run(path):
    header, rows = load(path)
    n = len(header)
    gi = n - 1
    feats = list(range(n - 1))
    # column parsing
    numeric = {}
    rng = {}
    for c in feats:
        vals = [tofloat(r[c]) for r in rows if c < len(r) and r[c] != "?"]
        ok = all(v is not None for v in vals) and len(vals) > 0
        numeric[c] = ok
        if ok:
            rng[c] = (max(vals) - min(vals)) or 1.0
    X = []
    for r in rows:
        x = []
        for c in feats:
            v = r[c] if c < len(r) else "?"
            if v == "?":
                x.append(None)
            elif numeric[c]:
                x.append(float(v))
            else:
                x.append(v)
        X.append(x)
    ys = []
    for r in rows:
        v = tofloat(r[gi]) if gi < len(r) else None
        ys.append(v)

    def dist(a, b):
        d = 0.0
        for i, c in enumerate(feats):
            u, v = a[i], b[i]
            if u is None or v is None:
                d += 0.5
            elif numeric[c]:
                d += abs(u - v) / rng[c]
            else:
                d += 0.0 if u == v else 1.0
        return d

    seen = []  # indices with known goal
    flagged = []
    warm = 8
    k = 5
    for i in range(len(rows)):
        if len(seen) >= warm:
            sg = sorted(ys[j] for j in seen)
            thr = sg[max(0, int(len(sg) * 0.25) - 1)]
            ds = sorted((dist(X[i], X[j]), ys[j]) for j in seen)[:k]
            w = [1.0 / (d + 0.05) for d, _ in ds]
            pred = sum(wi * y for wi, (_, y) in zip(w, ds)) / sum(w)
            if pred <= thr:
                flagged.append(i)
        if ys[i] is not None:
            seen.append(i)
    print("Rows: %d, flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("Flagged row numbers:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
