import sys, json
from ezr import Tbl, csv
from ask1 import rank


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[0], out[1:]


def gap(c, x, y):
    if x == "?" or y == "?":
        return 1.0
    if c.__class__.__name__ == "Sym":
        return 0.0 if x == y else 1.0
    try:
        return abs(c.norm(float(x)) - c.norm(float(y)))
    except Exception:
        return 0.0 if x == y else 1.0


def explain(path, a, b):
    t = Tbl(csv(path))
    _, raw = raw_rows(path)
    order = rank(t, [a, b])
    better = "a" if order[0] == a else "b"
    ra, rb = t.rows[a], t.rows[b]
    goals = {c.at for c in t.cols.y}
    reasons = []
    for c in t.cols.y:
        if ra[c.at] != rb[c.at]:
            reasons.append((c, gap(c, ra[c.at], rb[c.at])))
    others = []
    for c in t.cols.x:
        if ra[c.at] != rb[c.at]:
            others.append((c, gap(c, ra[c.at], rb[c.at])))
    others.sort(key=lambda p: -p[1])
    reasons += others[:6]
    items = [{"column": c.name, "a": raw[a][c.at], "b": raw[b][c.at]}
             for c, _ in reasons]
    return better, items, t, ra, rb


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, items, t, ra, rb = explain(path, a, b)
    print("Row %d vs row %d: row %s is the smellier (more likely flagged) method."
          % (a, b, better))
    print("Most relevant differences (a = row %d, b = row %d):" % (a, b))
    for it in items:
        print(" %s: a=%s b=%s" % (it["column"], it["a"], it["b"]))
    print("RESULT " + json.dumps({"better": better, "reasons": items}))


if __name__ == "__main__":
    main()
