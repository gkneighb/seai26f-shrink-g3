import sys, json
from ezr import Tbl, csv, Num


def candidates(vals):
    ds = sorted(set(vals))
    if len(ds) > 10:
        s = sorted(vals)
        ds = sorted({s[min(len(s) - 1, int(len(s) * k / 10))] for k in range(11)} | {s[0], s[-1]})
    return ds


def best_for(col, rows, bad, nb, ng):
    """Best value/range of one column: biggest share of bad minus share of good."""
    at = col.at
    pts = [(r[at], b) for r, b in zip(rows, bad) if r[at] != "?"]
    if not pts:
        return None
    best = None
    if isinstance(col, Num):
        ds = candidates([p[0] for p in pts])
        for i, lo in enumerate(ds):
            for hi in ds[i:]:
                inb = sum(1 for v, b in pts if b and lo <= v <= hi)
                ing = sum(1 for v, b in pts if not b and lo <= v <= hi)
                n = inb + ing
                if n < 0.1 * len(pts) or n > 0.8 * len(pts):
                    continue
                s = inb / nb - ing / ng
                if best is None or s > best[0]:
                    best = (s, {"column": col.name, "lo": lo, "hi": hi}, inb, ing)
    else:
        for v in set(p[0] for p in pts):
            inb = sum(1 for x, b in pts if b and x == v)
            ing = sum(1 for x, b in pts if not b and x == v)
            if inb + ing < 0.1 * len(pts):
                continue
            s = inb / nb - ing / ng
            if best is None or s > best[0]:
                best = (s, {"column": col.name, "value": v}, inb, ing)
    return best


def main(path):
    t = Tbl(csv(path))
    rows = [r for r in t.rows if all(r[c.at] != "?" for c in t.cols.y)]
    ds = [t.disty(r) for r in rows]
    thr = sorted(ds)[int(len(ds) * 0.75)]
    bad = [d >= thr for d in ds]
    nb = max(1, sum(bad))
    ng = max(1, len(bad) - sum(bad))
    found = []
    for c in t.cols.x:
        b = best_for(c, rows, bad, nb, ng)
        if b and b[0] > 0:
            found.append(b)
    found.sort(key=lambda b: -b[0])
    top = found[:6]
    print("Worst quarter of plans (by distance to heaven over all goals): %d of %d rows" % (sum(bad), len(rows)))
    print("What the bad plans have in common (share of bad vs share of good plans):")
    for s, f, inb, ing in top:
        if "value" in f:
            desc = "%s == %s" % (f["column"], f["value"])
        else:
            desc = "%s in %s..%s" % (f["column"], f["lo"], f["hi"])
        print("  %-28s bad %3.0f%%  good %3.0f%%" % (desc, 100 * inb / nb, 100 * ing / ng))
    return [f for _, f, _, _ in top]


if __name__ == "__main__":
    fs = main(sys.argv[1])
    print("RESULT " + json.dumps({"factors": fs}))
