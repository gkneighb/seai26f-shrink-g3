import sys, json
from ezr import Tbl, csv, Num, the


def prep(tbl):
    xs = tbl.cols.x
    nx = []
    for r in tbl.rows:
        nx.append([c.norm(r[c.at]) if isinstance(c, Num) else r[c.at] for c in xs])
    return nx, [isinstance(c, Num) for c in xs]


def dist(a, b, isnum):
    d = 0.0
    for u, v, n in zip(a, b, isnum):
        if u == "?" or v == "?":
            g = 1 if (u == "?" and v == "?") else 0.5
        elif n:
            g = abs(u - v)
        else:
            g = 0 if u == v else 1
        d += g * g
    return d


def scores(tbl, k=5, pool=600):
    rows = tbl.rows
    n = len(rows)
    nx, isnum = prep(tbl)
    ys = tbl.cols.y
    ny = [[y.norm(r[y.at]) if r[y.at] != "?" else None for y in ys] for r in rows]
    step = max(1, n // pool)
    cand = list(range(0, n, step))
    out = []
    for i in range(n):
        ds = sorted((dist(nx[i], nx[j], isnum), j) for j in cand if j != i)[:k]
        nb = [j for _, j in ds]
        tot, cnt = 0.0, 0
        for g in range(len(ys)):
            if ny[i][g] is None:
                continue
            vals = [ny[j][g] for j in nb if ny[j][g] is not None]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            tot += (ny[i][g] - m) ** 2
            cnt += 1
        out.append((tot / cnt) ** 0.5 if cnt else 0)
    return out


def main(file):
    tbl = Tbl(csv(file))
    s = scores(tbl)
    order = sorted(range(len(s)), key=lambda i: -s[i])
    top = order[:5]
    print("Rows whose goals disagree most with their nearest look-alike plans:")
    for i in top:
        print("row %d  strangeness %.3f" % (i, s[i]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1])
