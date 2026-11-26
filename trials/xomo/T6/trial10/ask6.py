import sys, json
from ezr import Tbl, csv, Num
from ask2 import guess


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[1:]


def quote(v, raw):
    return v if str(v) == raw else raw


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    raw = raw_rows(path)
    ia, ib = int(rows_wanted[0]), int(rows_wanted[1])
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    ys = tbl.cols.y
    tset = {ia, ib}
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and all(r[y.at] != "?" for y in ys)]

    def goals(r):
        if all(r[y.at] != "?" for y in ys):
            return list(r)
        g = guess(tbl, r, train)
        out = list(r)
        for y in ys:
            if out[y.at] == "?":
                out[y.at] = g[y.name]
        return out

    ga, gb = goals(ra), goals(rb)

    def d2h(g):
        return (sum(abs(y.norm(g[y.at]) - y.heaven) ** 2 for y in ys) / len(ys)) ** 0.5

    da, db = d2h(ga), d2h(gb)
    better = "a" if da <= db else "b"
    win, lose = (ga, gb) if better == "a" else (gb, ga)
    reasons = []
    ycand = []
    for y in ys:
        w, l = win[y.at], lose[y.at]
        if w == l:
            continue
        good = (w < l) if y.heaven == 0 else (w > l)
        if good:
            ycand.append((abs(y.norm(w) - y.norm(l)), y))
    ycand.sort(key=lambda t: -t[0])
    lines = []
    for _, y in ycand:
        reasons.append(y)
        lines.append("%s is better in plan %s (%s vs %s; %s)" % (
            y.name, better, win[y.at], lose[y.at],
            "lower is better" if y.heaven == 0 else "higher is better"))
    xc = []
    for c in tbl.cols.x:
        if ra[c.at] != rb[c.at]:
            xc.append((c.dist(ra[c.at], rb[c.at]), c))
    xc.sort(key=lambda t: -t[0])
    for _, c in xc[:3]:
        reasons.append(c)
        lines.append("Input %s differs: a=%s, b=%s" % (c.name, ra[c.at], rb[c.at]))

    print("Plan %s is better on distance to heaven (a=%.4f, b=%.4f; lower is better)."
          % (better, da, db))
    if better == "b":
        print("Note: the data does not support backing plan A.")
    for l in lines:
        print(" - " + l)
    out = []
    for c in reasons:
        out.append({"column": c.name,
                    "a": quote(ra[c.at], raw[ia][c.at]),
                    "b": quote(rb[c.at], raw[ib][c.at])})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
