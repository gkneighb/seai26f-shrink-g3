import sys, json
from ezr import Tbl, csv, show


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[0], out[1:]


def d2h(t, r):
    if any(r[y.at] == "?" for y in t.cols.y):
        return float("inf")
    return t.disty(r)


def main(path, a, b):
    t = Tbl(csv(path))
    header, raw = raw_rows(path)
    ra, rb = t.rows[a], t.rows[b]
    da, db = d2h(t, ra), d2h(t, rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    reasons = []
    # goals where the winner is genuinely better
    for y in t.cols.y:
        w, l = win[y.at], lose[y.at]
        if w == "?" or l == "?":
            continue
        better_goal = (w < l) if y.heaven == 0 else (w > l)
        if better_goal:
            reasons.append((0, y.at, y.norm(l) - y.norm(w) if y.heaven == 0
                            else y.norm(w) - y.norm(l)))
    goal_ats = [r[1] for r in reasons]
    # inputs that differ most
    xs = []
    for c in t.cols.x:
        if ra[c.at] == "?" or rb[c.at] == "?" or ra[c.at] == rb[c.at]:
            continue
        xs.append((c.dist(ra[c.at], rb[c.at]), c.at))
    xs.sort(reverse=True)
    ats = goal_ats + [at for _, at in xs[:3]]

    print("Plan %s is backed over plan %s." % (better.upper(),
                                               ("b" if better == "a" else "a").upper()))
    print("Distance to heaven (0 = ideal): row %d = %s, row %d = %s"
          % (a, show(da), b, show(db)))
    out = []
    for at in ats:
        name = header[at]
        va, vb = raw[a][at], raw[b][at]
        kind = "goal" if at in goal_ats else "input"
        print("  %s (%s): row %d = %s, row %d = %s" % (name, kind, a, va, b, vb))
        out.append({"column": name, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], int(args[1]), int(args[2]))
