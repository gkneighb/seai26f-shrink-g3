import sys, json
from ezr import Tbl, Num, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def smell(t, row):
    """Distance to heaven from the goals (0 = smelliest); '?' counts as unknown (0.5)."""
    ys = [row[c.at] for c in t.cols.y]
    ys = [v if num(v) else 0.5 for v in ys]
    return (sum((1 - v) ** 2 for v in ys) / max(1, len(ys))) ** 0.5


def gap(c, x, y):
    if x == "?" or y == "?":
        return 0
    if isinstance(c, Num) and num(x) and num(y):
        return abs(c.norm(x) - c.norm(y))
    return 0 if x == y else 1


def main(file, ia, ib):
    t = Tbl(csv(file))
    ra, rb = t.rows[ia], t.rows[ib]
    sa, sb = smell(t, ra), smell(t, rb)
    better = "a" if sa <= sb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wi, li = (ia, ib) if better == "a" else (ib, ia)
    gnames = [c.name for c in t.cols.y]
    print("Goals: %s (1 = smelly; higher is better for the client)" % ", ".join(gnames))
    print("Row %d goals: %s, distance to smelly %.3f" % (
        ia, [ra[c.at] for c in t.cols.y], sa))
    print("Row %d goals: %s, distance to smelly %.3f" % (
        ib, [rb[c.at] for c in t.cols.y], sb))
    print("Row %d is the more smelly one (flagged more strongly) than row %d." % (wi, li))
    diffs = []
    for c in t.cols.x:
        g = gap(c, ra[c.at], rb[c.at])
        if g > 0:
            diffs.append((g, c))
    diffs.sort(key=lambda p: -p[0])
    top = diffs[:5]
    print("Columns that differ most between the two methods (what the author can act on):")
    reasons = []
    for g, c in top:
        va, vb = ra[c.at], rb[c.at]
        print("  %s: row %d = %s, row %d = %s" % (c.name, ia, va, ib, vb))
        reasons.append({"column": c.name, "a": va, "b": vb})
    if not reasons:
        print("  (no differences in the independent columns)")
    print("Suggestion: reduce size, nesting, complexity and foreign-data access "
          "(LOC, CYCLO, MAXNESTING, ATFD, FDP) in the flagged method.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], int(args[1]), int(args[2]))
