import sys, json
from ezr import Tbl, csv, minkowski


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def build(path):
    src = list(csv(path))
    head, body = list(src[0]), src[1:]
    for j, h in enumerate(head):
        if h[:1].isupper() and any(
                j < len(r) and r[j] != "?" and not isnum(r[j]) for r in body):
            head[j] = h[0].lower() + h[1:]
    return Tbl([head] + body)


def d2h(t, row):
    ys = [y for y in t.cols.y if isnum(row[y.at])]
    return minkowski(ys, lambda y: abs(y.norm(row[y.at]) - y.heaven))


def main(path, extra):
    a, b = int(extra[0]), int(extra[1])
    t = build(path)
    raw = raw_rows(path)[1:]
    ra, rb = t.rows[a], t.rows[b]
    da, db = d2h(t, ra), d2h(t, rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    sign = 1 if better == "a" else -1

    reasons = []
    # goals first: every goal where the two plans differ
    goals = []
    for y in t.cols.y:
        va, vb = ra[y.at], rb[y.at]
        if isnum(va) and isnum(vb) and va != vb:
            gap = abs(y.norm(va) - y.norm(vb))
            wbetter = (abs(y.norm(win[y.at]) - y.heaven)
                       < abs(y.norm(lose[y.at]) - y.heaven))
            goals.append((not wbetter, -gap, y))
    goals.sort(key=lambda z: (z[0], z[1]))
    for _, _, y in goals:
        reasons.append(y)
    # then the biggest differences in the settings
    xs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb or va == "?" or vb == "?":
            continue
        xs.append((-c.dist(va, vb), c))
    xs.sort(key=lambda z: z[0])
    for _, c in xs[:5]:
        reasons.append(c)

    out = []
    print("Plan A distance-to-heaven: %.4f; plan B: %.4f (lower is better)" % (da, db))
    if better == "a":
        print("Plan A is the better plan, so backing A is supported.")
    else:
        print("Plan B scores better than plan A; the data does not support backing A.")
    for c in reasons:
        va, vb = raw[a][c.at], raw[b][c.at]
        kind = "goal" if c in t.cols.y else "setting"
        print("  %s (%s): A=%s  B=%s" % (c.name, kind, va, vb))
        out.append({"column": c.name, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
