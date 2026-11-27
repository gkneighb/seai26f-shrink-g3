import sys
from ezr import Tbl, csv, Num, show


def scores(tbl, k=5):
    rows = tbl.rows
    yc = tbl.cols.y[0]
    ok = [i for i, r in enumerate(rows) if r[yc.at] != "?"]
    ys = [rows[i][yc.at] for i in ok]
    n = len(ok)
    sd = yc.div() or 1.0
    out = {}
    for a in range(n):
        ra = rows[ok[a]]
        ds = []
        for b in range(n):
            if b == a:
                continue
            ds.append((tbl.distx(ra, rows[ok[b]]), ys[b]))
        ds.sort(key=lambda t: t[0])
        near = ds[:k]
        w = [1.0 / (d + 0.05) for d, _ in near]
        pred = sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)
        ysn = sorted(y for _, y in near)
        med = ysn[len(ysn) // 2]
        res = max(abs(ys[a] - pred), abs(ys[a] - med)) / sd
        out[ok[a]] = res
    return out


def main(argv):
    tbl = Tbl(csv(argv[1]))
    sc = scores(tbl)
    ranked = sorted(sc, key=lambda i: -sc[i])
    top = ranked[:5]
    print("Rows whose bill fits their settings worst (residual vs. nearest-setting runs):")
    for i in top:
        print("row %d  bill %s  score %s" % (i, show(tbl.rows[i][tbl.cols.y[0].at]), show(sc[i])))
    for a in argv[2:]:
        try:
            i = int(a)
            print("row %d score %s" % (i, show(sc.get(i))))
        except ValueError:
            pass
    import json
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
