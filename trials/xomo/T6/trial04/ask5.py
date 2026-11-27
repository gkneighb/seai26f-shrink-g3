import sys, json
from ezr import Tbl, csv, show, Num


def labelled(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def points(vals, k=12):
    d = sorted(set(vals))
    if len(d) <= k:
        return d
    return sorted(set(d[int(i * (len(d) - 1) / (k - 1))] for i in range(k)))


def best_for(c, rows, bad):
    nb = sum(bad)
    ng = len(bad) - nb
    if nb == 0 or ng == 0:
        return None
    best = None
    idx = [(r[c.at], b) for r, b in zip(rows, bad) if r[c.at] != "?"]
    if not idx:
        return None
    if isinstance(c, Num):
        pts = points([v for v, _ in idx])
        for i, lo in enumerate(pts):
            for hi in pts[i:]:
                if lo == pts[0] and hi == pts[-1]:
                    continue
                inb = sum(1 for v, b in idx if b and lo <= v <= hi)
                ing = sum(1 for v, b in idx if not b and lo <= v <= hi)
                s = inb / nb - ing / ng
                if best is None or s > best[0]:
                    best = (s, {"column": c.name, "lo": lo, "hi": hi})
    else:
        for val in set(v for v, _ in idx):
            inb = sum(1 for v, b in idx if b and v == val)
            ing = sum(1 for v, b in idx if not b and v == val)
            s = inb / nb - ing / ng
            if best is None or s > best[0]:
                best = (s, {"column": c.name, "value": val})
    return best


def main(path):
    t = Tbl(csv(path))
    rows = [r for r in t.rows if labelled(t, r)]
    ds = [t.disty(r) for r in rows]
    srt = sorted(ds)
    thr = srt[int(len(srt) * 0.75)]
    bad = [d > thr for d in ds]
    res = []
    for c in t.cols.x:
        b = best_for(c, rows, bad)
        if b and b[0] > 0:
            res.append(b)
    res.sort(key=lambda x: -x[0])
    res = res[:6]
    print("Worst quarter of plans (by distance to heaven over %s: %d of %d rows)"
          % (", ".join(y.name for y in t.cols.y), sum(bad), len(rows)))
    print("Factors most over-represented in bad plans:")
    for s, f in res:
        if "value" in f:
            desc = "%s = %s" % (f["column"], f["value"])
        else:
            desc = "%s in %s..%s" % (f["column"], show(f["lo"]), show(f["hi"]))
        print("  %s  (separation %s)" % (desc, show(s)))
    print("RESULT " + json.dumps({"factors": [f for _, f in res]}))


if __name__ == "__main__":
    main(sys.argv[1])
