import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def prep(t, train):
    xs = [c.at for c in t.cols.x]
    sd = {}
    for a in xs:
        v = [r[a] for r in train if isinstance(r[a], (int, float))]
        if v:
            mu = sum(v) / len(v)
            s = sqrt(sum((z - mu) ** 2 for z in v) / max(1, len(v) - 1))
        else:
            s = 1.0
        sd[a] = s or 1.0
    return xs, sd


def predict(vec, train, xs, sd, yat, k=5):
    ds = []
    for r in train:
        d = 0.0
        for a in xs:
            x, y = vec[a], r[a]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                d += ((x - y) / sd[a]) ** 2
            else:
                d += 0 if x == y else 1
        ds.append((d, r[yat]))
    ds.sort(key=lambda p: p[0])
    num = den = 0.0
    for d, y in ds[:k]:
        w = 1.0 / (sqrt(d) + 1e-6)
        num += w * y
        den += w
    return num / den


def cands(train, a, cur, m):
    vals = sorted(set(r[a] for r in train if r[a] != "?"))
    if len(vals) > m:
        vals = sorted(set(vals[int(q * (len(vals) - 1) / (m - 1))]
                          for q in range(m)))
    return [v for v in vals if v != cur]


def size(cur, new, s):
    if isinstance(cur, (int, float)) and isinstance(new, (int, float)):
        return abs(new - cur) / s
    return 1.0


def main(path, extra):
    t = Tbl(csv(path))
    i = int(extra[0])
    yat = t.cols.y[0].at
    allys = sorted(r[yat] for r in t.rows if r[yat] != "?")
    med = allys[len(allys) // 2]
    row = t.rows[i]
    train = [r for j, r in enumerate(t.rows) if j != i and r[yat] != "?"]
    xs, sd = prep(t, train)
    names = t.cols.names
    base = predict(row, train, xs, sd, yat)
    print("Row %d: %s = %s; typical (median) = %s; model estimate %.4g"
          % (i, names[yat], row[yat], med, base))
    target = med
    found = None
    c1 = {a: cands(train, a, row[a], 15) for a in xs}
    best = None
    for a in xs:
        for v in c1[a]:
            vec = list(row); vec[a] = v
            p = predict(vec, train, xs, sd, yat)
            if p < target:
                s = size(row[a], v, sd[a])
                if best is None or s < best[0]:
                    best = (s, {a: v}, p)
    if best is None:
        c2 = {a: cands(train, a, row[a], 7) for a in xs}
        for x in range(len(xs)):
            for y in range(x + 1, len(xs)):
                a, b = xs[x], xs[y]
                for va in c2[a]:
                    for vb in c2[b]:
                        vec = list(row); vec[a] = va; vec[b] = vb
                        p = predict(vec, train, xs, sd, yat)
                        if p < target:
                            s = size(row[a], va, sd[a]) + size(row[b], vb, sd[b])
                            if best is None or s < best[0]:
                                best = (s, {a: va, b: vb}, p)
    if best is None:
        # fallback: single change with lowest predicted bill
        lo = None
        for a in xs:
            for v in c1[a]:
                vec = list(row); vec[a] = v
                p = predict(vec, train, xs, sd, yat)
                if lo is None or p < lo[0]:
                    lo = (p, {a: v})
        best = (0, lo[1], lo[0])
    changes = {names[a]: v for a, v in best[1].items()}
    print("Recommended change (predicted bill %.4g):" % best[2])
    for a, v in best[1].items():
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
