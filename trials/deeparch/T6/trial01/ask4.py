import sys, json
from math import sqrt
from ezr import Tbl, csv


def stats(prior, xs):
    out = []
    for c in xs:
        v = [r[c] for r in prior if isinstance(r[c], (int, float))]
        if v:
            mu = sum(v) / len(v)
            sd = sqrt(sum((a - mu) ** 2 for a in v) / max(1, len(v) - 1))
        else:
            mu, sd = 0, 1
        out.append((mu, sd or 1.0))
    return out


def dist(a, b, xs, st):
    d = 0.0
    for c, (mu, sd) in zip(xs, st):
        x, y = a[c], b[c]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            d += ((x - y) / sd) ** 2
        else:
            d += 0 if x == y else 1
    return d


def predict(row, prior, yat, xs, k=5):
    st = stats(prior, xs)
    ds = sorted((dist(row, r, xs, st), j) for j, r in enumerate(prior))[:k]
    num = den = 0.0
    for d, j in ds:
        w = 1.0 / (sqrt(d) + 1e-6)
        num += w * prior[j][yat]
        den += w
    return num / den


def run(t, warm=10):
    xs = [c.at for c in t.cols.x]
    yat = t.cols.y[0].at
    prior, flagged = [], []
    for i, r in enumerate(t.rows):
        if len(prior) >= warm:
            ys = sorted(p[yat] for p in prior)
            thr = ys[int(0.25 * (len(ys) - 1))]
            if predict(r, prior, yat, xs) <= thr:
                flagged.append(i)
        if r[yat] != "?":
            prior.append(r)
    return flagged


def main(path, extra):
    t = Tbl(csv(path))
    flagged = run(t)
    print("Flagged %d of %d configs as likely cheap (best quarter):"
          % (len(flagged), len(t.rows)))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
