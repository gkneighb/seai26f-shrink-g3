import sys, json
from ezr import Tbl, csv
from ask8 import prep, gap


def loo_residuals(t, k=5):
    y, xs, known, sd = prep(t)
    res = []
    for i in known:
        r = t.rows[i]
        ds = []
        for j in known:
            if j == i:
                continue
            s = t.rows[j]
            d = 0.0
            for c in xs:
                g = gap(c, r[c.at], s[c.at], sd)
                d += g * g
            ds.append((d, s[y]))
        if not ds:
            continue
        ds.sort(key=lambda z: z[0])
        near = ds[:k]
        w = [1.0 / (d ** 0.5 + 1e-3) for d, _ in near]
        pred = sum(wi * b for wi, (_, b) in zip(w, near)) / sum(w)
        res.append((abs(r[y] - pred), i, r[y], pred))
    return res


def strange(t, n=5):
    res = loo_residuals(t)
    res.sort(key=lambda z: (-z[0], z[1]))
    return res[:n]


def main(path, picks=None):
    t = Tbl(csv(path))
    top = strange(t)
    print("Runs whose bill fits their settings worst (actual vs. bill of similar configs):")
    for e, i, a, p in top:
        print("row %d: bill %s, similar configs suggest about %.3f (gap %.3f)" % (i, a, p, e))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
