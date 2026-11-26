import sys, json
from ezr import Tbl, csv
from ask4 import scales, dist, isnum


def load(path):
    return Tbl(csv(path))


def residuals(tbl, idx, k=5):
    """Leave-one-out nearest-neighbour bill guess; residual = |actual - guess|."""
    xs = tbl.cols.x
    y = tbl.cols.y[0]
    hist = [(tbl.rows[i], tbl.rows[i][y.at], i) for i in idx
            if 0 <= i < len(tbl.rows) and isnum(tbl.rows[i][y.at])]
    if len(hist) < 3:
        return []
    sc = scales(xs, [(r, v) for r, v, _ in hist])
    out = []
    for r, v, i in hist:
        ds = sorted((dist(xs, sc, r, h[0]), h[2], h[1])
                    for h in hist if h[2] != i)[:k]
        num = den = 0.0
        for d, _, hv in ds:
            w = 1.0 / (d + 1e-6)
            num += w * hv
            den += w
        g = num / den
        out.append((abs(v - g), i, v, g))
    return out


def main():
    tbl = load(sys.argv[1])
    n = len(tbl.rows)
    idx = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else list(range(n))
    res = residuals(tbl, idx)
    res.sort(key=lambda p: (-p[0], p[1]))
    top = res[:5]
    y = tbl.cols.y[0]
    print("Runs whose bill (%s) fits their settings worst "
          "(actual vs guess from the 5 most similar other runs)" % y.name)
    for r, i, v, g in top:
        print("row %d: bill=%s, expected about %.4g (off by %.4g)" % (i, v, g, r))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main()
