import sys, json
from itertools import combinations
from ezr import Tbl, csv, Num

K = 5


def predict(t, row, pool, ri):
    ds = sorted(((t.distx(row, r), j) for j, r in enumerate(pool)))[:K]
    ws = [(1.0 / (d + 1e-3), pool[j][ri]) for d, j in ds]
    tot = sum(w for w, _ in ws)
    return sum(w * v for w, v in ws) / tot


def cost(c, a, b):
    if a == "?" or b == "?":
        return 1.0
    if isinstance(c, Num):
        return abs(c.norm(a) - c.norm(b))
    return 1.0 if a != b else 0.0


def main(path, n):
    t = Tbl(csv(path))
    rows = t.rows
    ri = t.cols.names.index("RISKS-")
    known = [r for r in rows if r[ri] != "?"]
    rs = sorted(r[ri] for r in known)
    thr = rs[int(len(rs) * 0.75)]
    row = rows[n]
    pool = [r for i, r in enumerate(rows) if i != n and r[ri] != "?"]
    print("Riskiest-quarter threshold (RISKS- >= %s)" % thr)
    if row[ri] != "?" and row[ri] < thr:
        print("Row %d is not in the riskiest quarter; no change needed." % n)
        return {"changes": {}}
    print("Row %d RISKS- is %s" % (n, row[ri]))
    base = predict(t, row, pool, ri)
    print("Model estimate for current plan: %.3f" % base)

    cands = []
    for c in t.cols.x:
        vals = sorted({r[c.at] for r in pool if r[c.at] != "?"}, key=str)
        for v in vals:
            if v == row[c.at]:
                continue
            k = cost(c, row[c.at], v)
            new = list(row)
            new[c.at] = v
            p = predict(t, new, pool, ri)
            cands.append((k, p, c, v))
    ok = [x for x in cands if x[1] < thr]
    best = None
    if ok:
        ok.sort(key=lambda x: (x[0], x[1]))
        k, p, c, v = ok[0]
        best = ({c.name: v}, p, k)
    else:
        top = sorted(cands, key=lambda x: x[1])[:40]
        res = []
        for a, b in combinations(top, 2):
            if a[2].at == b[2].at:
                continue
            new = list(row)
            new[a[2].at] = a[3]
            new[b[2].at] = b[3]
            p = predict(t, new, pool, ri)
            if p < thr:
                res.append((a[0] + b[0], p, a, b))
        if res:
            res.sort(key=lambda x: (x[0], x[1]))
            k, p, a, b = res[0]
            best = ({a[2].name: a[3], b[2].name: b[3]}, p, k)
        elif cands:
            k, p, c, v = min(cands, key=lambda x: x[1])
            best = ({c.name: v}, p, k)
            print("No change reaches the threshold by the model; giving the most helpful one.")
    if best is None:
        print("No change found.")
        return {"changes": {}}
    ch, p, k = best
    for name, v in ch.items():
        print("Change %s from %s to %s" % (name, row[t.cols.names.index(name)], v))
    print("Estimated RISKS- after change: %.3f (threshold %s)" % (p, thr))
    return {"changes": ch}


if __name__ == "__main__":
    res = main(sys.argv[1], int(sys.argv[2]))
    print("RESULT " + json.dumps(res))
