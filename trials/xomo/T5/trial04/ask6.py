import sys
from ezr import Tbl, csv, minkowski, the


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[1:]


def quote(raw):
    # numbers stay numbers when that is exact; otherwise keep the raw text
    for conv in (int, float):
        try:
            v = conv(raw)
            if repr(v) == raw:
                return v
        except ValueError:
            pass
    return raw


def goal_loss(y, row):
    return abs(y.norm(row[y.at]) - y.heaven)


def main(path, a, b):
    tbl = Tbl(csv(path))
    raw = raw_rows(path)
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wn, ln = (a, b) if better == "a" else (b, a)

    print("Plan A = row %d, plan B = row %d." % (a, b))
    print("Distance to ideal over all goals (0 = best): A %.3f, B %.3f."
          % (da, db))
    if better == "a":
        print("The data supports backing plan A.")
    else:
        print("The data does NOT support plan A: plan B is better overall.")

    diffs = []
    for y in tbl.cols.y:
        lw, ll = goal_loss(y, win), goal_loss(y, lose)
        diffs.append((ll - lw, y))
    diffs.sort(key=lambda t: -t[0])
    chosen = [y for d, y in diffs if d > 0]
    if not chosen:
        chosen = [y for d, y in diffs]

    reasons = []
    for y in chosen:
        name = y.name
        va, vb = ra[y.at], rb[y.at]
        print("- %s: plan A %s vs plan B %s (lower is better); the better plan "
              "is %s." % (name, va, vb,
                          "A" if goal_loss(y, ra) < goal_loss(y, rb)
                          else "B" if goal_loss(y, ra) > goal_loss(y, rb)
                          else "tied"))
        reasons.append({"column": name,
                        "a": quote(raw[a][y.at]),
                        "b": quote(raw[b][y.at])})
    worse = [y.name for d, y in diffs if d < 0]
    if worse:
        print("Trade-off: the better plan is weaker on " + ", ".join(worse) + ".")

    print("RESULT " + __import__("json").dumps(
        {"better": better, "reasons": reasons}))


if __name__ == "__main__":
    args = sys.argv[1:]
    a = int(args[1]) if len(args) > 1 else 0
    b = int(args[2]) if len(args) > 2 else 1
    main(args[0], a, b)
