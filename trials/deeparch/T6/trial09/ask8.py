import sys, json
from itertools import combinations
from math import sqrt
from ezr import Tbl, csv, Num


def prep(t):
    y = t.cols.y[0].at
    xs = t.cols.x
    known = [i for i, r in enumerate(t.rows) if r[y] != "?"]
    sd = {}
    for c in xs:
        if isinstance(c, Num):
            v = [t.rows[i][c.at] for i in known if t.rows[i][c.at] != "?"]
            if v:
                mu = sum(v) / len(v)
                s = sqrt(sum((z - mu) ** 2 for z in v) / max(1, len(v) - 1))
            else:
                s = 1.0
            sd[c.at] = s or 1.0
        else:
            sd[c.at] = 1.0
    return y, xs, known, sd


def gap(c, a, b, sd):
    if a == "?" or b == "?":
        return 1.0
    if isinstance(c, Num):
        return (a - b) / sd[c.at]
    return 0.0 if a == b else 1.0


def predict(t, xs, known, sd, y, x, k=5):
    ds = []
    for i in known:
        r = t.rows[i]
        d = 0.0
        for c in xs:
            g = gap(c, x[c.at], r[c.at], sd)
            d += g * g
        ds.append((d, r[y]))
    ds.sort(key=lambda z: z[0])
    near = ds[:k]
    w = [1.0 / (sqrt(d) + 1e-3) for d, _ in near]
    return sum(wi * b for wi, (_, b) in zip(w, near)) / sum(w)


def cand_values(t, c, known):
    vals = [t.rows[i][c.at] for i in known if t.rows[i][c.at] != "?"]
    d = sorted(set(vals), key=lambda v: (str(type(v)), v))
    if len(d) > 10 and isinstance(c, Num):
        s = sorted(vals)
        d = sorted({s[min(len(s) - 1, int(len(s) * q / 10))] for q in range(11)})
    return d


def recommend(t, ri):
    y, xs, known, sd = prep(t)
    ys = sorted(t.rows[i][y] for i in known)
    med = ys[len(ys) // 2]
    row = t.rows[ri]
    cur = row[y] if row[y] != "?" else predict(t, xs, known, sd, y, row)
    if cur <= med:
        return {}, med, cur, cur
    base = list(row)
    cands = {c.at: [v for v in cand_values(t, c, known) if v != row[c.at]] for c in xs}
    byat = {c.at: c for c in xs}
    # singles
    singles = []
    for a, vs in cands.items():
        for v in vs:
            x = list(base)
            x[a] = v
            p = predict(t, xs, known, sd, y, x)
            cost = abs(gap(byat[a], v, row[a], sd))
            singles.append((p, cost, a, v))
    ok = [s for s in singles if s[0] < med]
    if ok:
        p, cost, a, v = min(ok, key=lambda s: (s[1], s[0]))
        return {byat[a].name: v}, med, cur, p
    # pairs among the most promising columns
    bestcol = {}
    for p, cost, a, v in singles:
        if a not in bestcol or p < bestcol[a]:
            bestcol[a] = p
    top = sorted(bestcol, key=lambda a: bestcol[a])[:6]
    pairs = []
    for a, b in combinations(top, 2):
        for va in cands[a]:
            for vb in cands[b]:
                x = list(base)
                x[a], x[b] = va, vb
                p = predict(t, xs, known, sd, y, x)
                cost = abs(gap(byat[a], va, row[a], sd)) + abs(gap(byat[b], vb, row[b], sd))
                pairs.append((p, cost, a, va, b, vb))
    ok = [s for s in pairs if s[0] < med]
    pool = ok if ok else pairs
    if pool:
        s = min(pool, key=(lambda s: (s[1], s[0])) if ok else (lambda s: s[0]))
        return {byat[s[2]].name: s[3], byat[s[4]].name: s[5]}, med, cur, s[0]
    s = min(singles, key=lambda s: s[0])
    return {byat[s[2]].name: s[3]}, med, cur, s[0]


def main(path, picks=None):
    t = Tbl(csv(path))
    ri = int(picks[0])
    ch, med, cur, p = recommend(t, ri)
    print("Row %d bill %s; typical (median) bill %s." % (ri, cur, med))
    if not ch:
        print("Already at or under the typical bill; no change needed.")
    else:
        print("Smallest knob change (predicted bill about %.3f):" % p)
        for k, v in ch.items():
            print("  %s: %s -> %s" % (k, t.rows[ri][t.cols.names.index(k)], v))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
