import sys, json
from ezr import Tbl, csv
from ask1 import score


def tie(t, r):
    names = t.cols.names
    idx = [names.index(n) for n in ("ATFD_method", "LOC_method", "CYCLO_method") if n in names]
    return -sum(r[i] if isinstance(r[i], (int, float)) else 0 for i in idx)


def gap(c, x, y):
    if x == "?" or y == "?":
        return 0
    if x == y:
        return 0
    try:
        return abs(c.norm(x) - c.norm(y)) if hasattr(c, "mu") else 1
    except Exception:
        return 1


def explain(path, a, b):
    t = Tbl(csv(path))
    ra, rb = t.rows[a], t.rows[b]
    ka = (score(t, ra), tie(t, ra), a)
    kb = (score(t, rb), tie(t, rb), b)
    better = "a" if ka <= kb else "b"
    cols = []
    for c in t.cols.y + t.cols.x:
        g = gap(c, ra[c.at], rb[c.at])
        if g > 0:
            cols.append((g, c))
    goals = [(g, c) for g, c in cols if c in t.cols.y]
    xs = sorted([(g, c) for g, c in cols if c not in t.cols.y], key=lambda p: -p[0])[:5]
    chosen = goals + xs
    reasons = [{"column": c.name, "a": ra[c.at], "b": rb[c.at]} for _, c in chosen]
    return better, reasons, t


def main(path, a, b):
    better, reasons, t = explain(path, a, b)
    w, l = (a, b) if better == "a" else (b, a)
    print("Row %d is the stronger smell flag (row %d is weaker)." % (w, l))
    print("Metrics where the two methods differ most (a=row %d, b=row %d):" % (a, b))
    for r in reasons:
        print("  %s: a=%s, b=%s" % (r["column"], r["a"], r["b"]))
    print("To act: reduce the metrics on the flagged method (size, complexity, "
          "foreign data access) toward the values of the unflagged one.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], int(args[1]), int(args[2]))
