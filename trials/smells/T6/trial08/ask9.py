import sys, json
from ezr import Tbl, csv, Num


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def strangeness(t):
    # Distance of each row from the codebase centroid, using x columns only
    # (goals excluded). Numeric columns: robust z-score; symbolic: rarity.
    rows = t.rows
    n = len(rows)
    scores = [0.0] * n
    for c in t.cols.x:
        vals = [r[c.at] for r in rows]
        if isinstance(c, Num):
            xs = sorted(v for v in vals if isnum(v))
            if len(xs) < 2:
                continue
            med = xs[len(xs) // 2]
            q1 = xs[len(xs) // 4]
            q3 = xs[(3 * len(xs)) // 4]
            scale = q3 - q1
            if scale <= 0:
                sd = c.div()
                scale = sd if sd > 0 else 1.0
            for i, v in enumerate(vals):
                if isnum(v):
                    z = abs(v - med) / scale
                    scores[i] += min(z, 50.0) ** 2 if z < 50 else 2500.0
        else:
            cnt = {}
            for v in vals:
                if v != "?":
                    cnt[v] = cnt.get(v, 0) + 1
            for i, v in enumerate(vals):
                if v != "?":
                    p = cnt[v] / n
                    scores[i] += (1 - p) ** 2 * 4
    k = max(1, len(t.cols.x))
    return [(s / k) ** 0.5 for s in scores]


def main(path, picks=None):
    t = Tbl(csv(path))
    n = len(t.rows)
    if n == 0:
        print("No methods.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    sc = strangeness(t)
    order = sorted(range(n), key=lambda i: (-sc[i], i))
    top = order[:5]
    names = t.cols.names
    loc = names.index("LOC_method") if "LOC_method" in names else None
    cyc = names.index("CYCLO_method") if "CYCLO_method" in names else None
    print("Five methods least like the rest of the codebase (possibly generated), strangest first:")
    for i in top:
        r = t.rows[i]
        extra = ""
        if loc is not None:
            extra += " LOC=%s" % r[loc]
        if cyc is not None:
            extra += " CYCLO=%s" % r[cyc]
        print("row %d: strangeness=%.3f%s" % (i, sc[i], extra))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
