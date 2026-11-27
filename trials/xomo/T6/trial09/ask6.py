import sys, json
from ezr import Tbl, csv, minkowski
from ask2 import guess, known


def goal_values(t, i, train):
    """Goal values for row i; unknown ones are estimated from near, costed plans."""
    row = t.rows[i]
    est = None
    out = {}
    for c in t.cols.y:
        v = row[c.at]
        if v == "?":
            if est is None:
                est = guess(t, row, train) if train else {}
            v = est.get(c.name, "?")
        out[c.name] = v
    return out


def score(t, vals):
    ys = [c for c in t.cols.y if vals[c.name] != "?"]
    if not ys:
        return float("inf")
    return minkowski(ys, lambda y: abs(y.norm(vals[y.name]) - y.heaven))


def main(path, args):
    t = Tbl(csv(path))
    a, b = int(args[0]), int(args[1])
    rows = t.rows
    train = [r for i, r in enumerate(rows) if i not in (a, b) and known(t, r)]
    va, vb = goal_values(t, a, train), goal_values(t, b, train)
    sa, sb = score(t, va), score(t, vb)
    better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    print("Row a = %d (distance to heaven %.4f), row b = %d (%.4f); lower is better."
          % (a, sa, b, sb))
    print("Plan %s is the better plan (row %d)." % (better.upper(), win))
    if better == "b":
        print("Note: the data does not support backing plan A; plan B scores better.")

    reasons = []
    print("Goal comparison (lower is better):")
    for c in t.cols.y:
        x, y = rows[a][c.at], rows[b][c.at]
        if x == y:
            continue
        wv = (va if better == "a" else vb)[c.name]
        lv = (vb if better == "a" else va)[c.name]
        if wv != "?" and lv != "?":
            verdict = ("the chosen plan is lower" if wv < lv
                       else "the chosen plan is higher (a trade-off)")
        else:
            verdict = "estimated from similar plans"
        print("  %s: a=%s b=%s -> %s" % (c.name, x, y, verdict))
        reasons.append((0, -abs(c.norm(va[c.name]) - c.norm(vb[c.name]))
                        if "?" not in (va[c.name], vb[c.name]) else 0,
                        {"column": c.name, "a": x, "b": y}))

    diffs = []
    for c in t.cols.x:
        x, y = rows[a][c.at], rows[b][c.at]
        if x == y:
            continue
        d = c.dist(x, y)
        diffs.append((d, {"column": c.name, "a": x, "b": y}))
    diffs.sort(key=lambda z: -z[0])
    print("Largest differences in project inputs:")
    for d, r in diffs[:5]:
        print("  %s: a=%s b=%s (normalised gap %.2f)" % (r["column"], r["a"], r["b"], d))
        reasons.append((1, -d, r))

    reasons.sort(key=lambda z: (z[0], z[1]))
    out = [z[2] for z in reasons][:8]
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
