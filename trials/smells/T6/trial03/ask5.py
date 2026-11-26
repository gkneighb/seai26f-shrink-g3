import sys, json
from ezr import Tbl, Tree, Num, csv


def load(path):
    return Tbl(csv(path))


def best_path(t, path=()):
    if t.at is None:
        return t.mu, path
    a = best_path(t.yes, path + ((t.at, True, t.v),))
    b = best_path(t.no, path + ((t.at, False, t.v),))
    return a if a[0] <= b[0] else b


def factors(tbl, ok, path):
    cols = tbl.cols.all
    merged = {}
    order = []
    for at, yes, v in path:
        c = cols[at]
        vals = [r[at] for r in ok if isinstance(r[at], (int, float))
                and not isinstance(r[at], bool)]
        if isinstance(c, Num):
            if not vals:
                continue
            lo, hi = merged.get(at, (min(vals), max(vals)))
            if yes:
                hi = min(hi, v)
            else:
                above = [x for x in vals if x > v]
                lo = max(lo, min(above) if above else v)
            if at not in merged:
                order.append(at)
            merged[at] = (lo, hi)
        else:
            if yes and at not in merged:
                order.append(at)
                merged[at] = ("sym", v)
    out = []
    for at in order:
        m = merged[at]
        name = cols[at].name
        if m[0] == "sym":
            out.append({"column": name, "value": m[1]})
        else:
            out.append({"column": name, "lo": m[0], "hi": m[1]})
    return out[:6]


def main(argv):
    tbl = load(argv[1])
    ys = tbl.cols.y
    ok = [r for r in tbl.rows
          if all(isinstance(r[y.at], (int, float)) for y in ys)]
    out = []
    if len(ok) >= 2:
        tr = Tree(tbl, ok)
        if tr.at is not None:
            mu, path = best_path(tr)
            out = factors(tbl, ok, path)
            print("Smelliest region of the tree (mean distance to smelly %.3f):" % mu)
    if out:
        print("Metrics that make methods smelly:")
        for f in out:
            if "value" in f:
                print("  %s = %s" % (f["column"], f["value"]))
            else:
                print("  %s in %s..%s" % (f["column"], f["lo"], f["hi"]))
    else:
        print("No metric separates the smelly methods.")
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main(sys.argv)
