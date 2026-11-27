import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks, adds


def load(path):
    return Tbl(csv(path))


def split(tbl, col, pred, subset=None):
    names = tbl.cols.names
    if col not in names:
        return None
    at = names.index(col)
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if subset is None else subset
    a, b = [], []
    for i in idx:
        if not (0 <= i < len(tbl.rows)):
            continue
        r = tbl.rows[i]
        v = r[y.at]
        if v == "?" or r[at] == "?":
            continue
        (a if pred(r[at]) else b).append(v)
    return sorted(a), sorted(b)


def verdict(groups):
    if groups is None:
        return "SAME", None
    a, b = groups
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    stats = (cohen(a, b), cliffs(a, b), ks(a, b))
    return ("SAME" if same(a, b) else "DIFFERENT"), stats


def med(t):
    return t[len(t) // 2] if t else float("nan")


def report(label, groups, res, stats, na, nb):
    print("%s: n=%d vs n=%d" % (label, na, nb))
    if groups and groups[0] and groups[1]:
        print("  median bill: %s vs %s" % (med(groups[0]), med(groups[1])))
        print("  mean bill: %.4g vs %.4g" % (sum(groups[0]) / na, sum(groups[1]) / nb))
    if stats:
        print("  cohen=%.3f cliffs=%.3f ks=%.3f" % stats)
    print("  verdict: %s" % res)


def main():
    tbl = load(sys.argv[1])
    subset = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    out = {}
    g = split(tbl, "batch_size", lambda v: v == 1, subset)
    res, st = verdict(g)
    print("Does batch size (1 vs all others) change the training bill?")
    report("batch_size=1 vs others", g, res, st,
           len(g[0]) if g else 0, len(g[1]) if g else 0)
    out["named"] = res
    c = split(tbl, "coin", lambda v: v == "heads", subset)
    res2, st2 = verdict(c)
    report("coin heads vs tails (check)", c, res2, st2,
           len(c[0]) if c else 0, len(c[1]) if c else 0)
    out["coin"] = res2
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
