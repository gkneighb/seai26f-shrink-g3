import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def predict(X, y, x, k=5):
    n = len(X)
    d = len(x)
    means, sds = [], []
    for j in range(d):
        v = [r[j] for r in X if r[j] is not None]
        m = sum(v) / len(v) if v else 0.0
        s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) if v else 1.0
        means.append(m)
        sds.append(s if s > 1e-12 else 1.0)

    def z(r):
        return [((r[j] - means[j]) / sds[j]) if r[j] is not None else 0.0 for j in range(d)]

    zx = z(x)
    dist = []
    for r, t in zip(X, y):
        zr = z(r)
        dd = math.sqrt(sum((a - b) ** 2 for a, b in zip(zx, zr)))
        dist.append((dd, t))
    dist.sort(key=lambda p: p[0])
    nb = dist[:k]
    w = [1.0 / (p[0] + 0.1) for p in nb]
    return sum(wi * p[1] for wi, p in zip(w, nb)) / sum(w)


def run(path):
    header, rows = load(path)
    gi = len(header) - 1
    X, y = [], []
    flagged = []
    warm = 8
    for i, row in enumerate(rows):
        feats = [num(c) for c in row[:gi]]
        g = num(row[gi]) if len(row) > gi else None
        if len(y) >= warm:
            s = sorted(y)
            thr = s[max(0, int(0.25 * len(s)) - 1)]
            thr = s[int(0.25 * (len(s) - 1))]
            p = predict(X, y, feats)
            if p <= thr:
                flagged.append(i)
        if g is not None:
            X.append(feats)
            y.append(g)
    print(f"Rows: {len(rows)}; flagged as likely cheap (best quarter): {len(flagged)}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
