import sys
from ezr import Tbl, csv, Num, the, show


def predict(tbl, pool, row, ri, k=7):
    ds = sorted(((tbl.distx(row, r), r[ri]) for r in pool), key=lambda t: t[0])
    top = ds[:k]
    return sum(v for _, v in top) / len(top)


def analyse(file, n):
    tbl = Tbl(csv(file))
    cols = tbl.cols
    names = cols.names
    ri = names.index("RISKS-")
    rows = tbl.rows
    risks = sorted(r[ri] for r in rows)
    q = risks[int(len(risks) * 0.75)]
    row = rows[n]
    print("rows:", len(rows), "riskiest-quarter threshold RISKS- >=", show(q))
    print("row", n, "RISKS- =", show(row[ri]))
    if row[ri] < q:
        print("Row is not in the riskiest quarter; no change needed.")
        return {}
    pool = [r for r in rows if r is not row]
    if len(pool) > 600:
        pool = pool[:0] + [pool[i * len(pool) // 600] for i in range(600)]
    cand = [c for c in cols.x if c.name not in ("DATA", "KLOC")]
    vals = {c.at: sorted({r[c.at] for r in rows if r[c.at] != "?"}, key=str)
            for c in cand}
    cur = list(row)
    changes = {}
    print("predicted RISKS- now:", show(predict(tbl, pool, cur, ri)))
    for step in range(5):
        opts = []
        for c in cand:
            if c.at in changes:
                continue
            for v in vals[c.at]:
                if v == cur[c.at]:
                    continue
                t = list(cur)
                t[c.at] = v
                p = predict(tbl, pool, t, ri)
                if isinstance(c, Num):
                    cost = abs(c.norm(v) - c.norm(cur[c.at]))
                else:
                    cost = 1
                opts.append((p, cost, c.at, v))
        if not opts:
            break
        good = [o for o in opts if o[0] < q]
        if good:
            p, cost, at, v = min(good, key=lambda o: (o[1], o[0]))
        else:
            p, cost, at, v = min(opts, key=lambda o: (o[0], o[1]))
        cur[at] = v
        changes[at] = v
        print("change %s: %s -> %s (predicted RISKS- %s)" %
              (names[at], show(row[at]), show(v), show(p)))
        if p < q:
            break
    return {names[a]: v for a, v in changes.items()}


def main():
    file = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ch = analyse(file, n)
    import json
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
