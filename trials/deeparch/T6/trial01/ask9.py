import sys, json
from math import sqrt
from ezr import Tbl, csv
from ask8 import prep


def loo_residuals(t, k=5):
    yat = t.cols.y[0].at
    train = [(i, r) for i, r in enumerate(t.rows) if r[yat] != "?"]
    rows = [r for _, r in train]
    xs, sd = prep(t, rows)
    out = []
    for i, r in train:
        ds = []
        for j, s in train:
            if j == i:
                continue
            d = 0.0
            for a in xs:
                x, y = r[a], s[a]
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    d += ((x - y) / sd[a]) ** 2
                else:
                    d += 0 if x == y else 1
            ds.append((d, s[yat]))
        ds.sort(key=lambda p: p[0])
        num = den = 0.0
        for d, y in ds[:k]:
            w = 1.0 / (sqrt(d) + 1e-6)
            num += w * y
            den += w
        pred = num / den if den else r[yat]
        out.append((abs(r[yat] - pred), i, r[yat], pred))
    return out


def main(path, extra):
    t = Tbl(csv(path))
    res = loo_residuals(t)
    res.sort(key=lambda p: (-p[0], p[1]))
    top = res[:5]
    print("Runs whose bill least fits their settings (vs. similar runs):")
    print("row, actual bill, expected bill, gap")
    for g, i, a, p in top:
        print(i, a, round(p, 4), round(g, 4))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
