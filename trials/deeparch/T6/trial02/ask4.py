import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def scales(xs, hist):
    """Per-column mean and sd, from earlier rows only."""
    out = []
    for c in xs:
        vals = [h[0][c.at] for h in hist if isnum(h[0][c.at])]
        if vals:
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
        else:
            mu, sd = 0.0, 1.0
        out.append((mu, sd or 1.0))
    return out


def dist(xs, sc, a, b):
    d = 0.0
    for c, (mu, sd) in zip(xs, sc):
        p, q = a[c.at], b[c.at]
        if p == "?" or q == "?":
            d += 1.0
        elif isnum(p) and isnum(q):
            d += min(4.0, abs(p - q) / sd) ** 2
        else:
            d += 0.0 if p == q else 1.0
    return d ** 0.5


def predict(xs, hist, row, k=5):
    sc = scales(xs, hist)
    ds = sorted(((dist(xs, sc, row, h[0]), j) for j, h in enumerate(hist)))[:k]
    num = den = 0.0
    for d, j in ds:
        w = 1.0 / (d + 1e-6)
        num += w * hist[j][1]
        den += w
    return num / den


def run(tbl, order, warm=10, q=0.25):
    xs = tbl.cols.x
    y = tbl.cols.y[0]
    hist, flagged = [], []
    for i in order:
        row = tbl.rows[i]
        if len(hist) >= warm:
            ys = sorted(h[1] for h in hist)
            thr = ys[int(q * (len(ys) - 1))]
            if predict(xs, hist, row) <= thr:
                flagged.append(i)
        v = row[y.at]
        if v != "?":
            hist.append((row, v))
    return flagged


def main():
    tbl = load(sys.argv[1])
    n = len(tbl.rows)
    if len(sys.argv) > 2:
        order = [int(a) for a in sys.argv[2:] if 0 <= int(a) < n]
    else:
        order = list(range(n))
    flagged = run(tbl, order)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter of bills)"
          % (len(flagged), len(order)))
    print("Rule: nearest-neighbour bill guess from earlier rows only; flag if it falls in the cheapest quarter seen so far")
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
