import sys, json
from ezr import Tbl, csv, thing, minkowski


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def quote(s):
    v = thing(s)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and str(v) == s:
        return v
    return s


def d2h(t, row, ys):
    return minkowski(ys, lambda y: abs(y.norm(row[y.at]) - y.heaven))


def main(path, a, b):
    t = Tbl(csv(path))
    raw = raw_rows(path)[1:]
    ra, rb = t.rows[a], t.rows[b]
    ys = [y for y in t.cols.y if ra[y.at] != "?" and rb[y.at] != "?"]
    da, db = d2h(t, ra, ys), d2h(t, rb, ys)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    print("Plan A (row %d) distance to heaven: %.4f" % (a, da))
    print("Plan B (row %d) distance to heaven: %.4f" % (b, db))
    print("Plan %s is closer to the ideal across the goals (lower is better)."
          % better.upper())
    reasons = []
    for y in ys:
        wv, lv = win[y.at], lose[y.at]
        if wv < lv:
            reasons.append(y)
            print("  %s: winner %s vs loser %s (lower, so better)"
                  % (y.name, raw[a if better == "a" else b][y.at],
                     raw[b if better == "a" else a][y.at]))
    for y in ys:
        if win[y.at] > lose[y.at]:
            print("  Trade-off: %s is worse for the chosen plan (%s vs %s)"
                  % (y.name, raw[a if better == "a" else b][y.at],
                     raw[b if better == "a" else a][y.at]))
    if not reasons:
        reasons = [y for y in ys if ra[y.at] != rb[y.at]]
    out = [{"column": y.name, "a": quote(raw[a][y.at]), "b": quote(raw[b][y.at])}
           for y in reasons]
    return {"better": better, "reasons": out}


if __name__ == "__main__":
    res = main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print("RESULT " + json.dumps(res))
