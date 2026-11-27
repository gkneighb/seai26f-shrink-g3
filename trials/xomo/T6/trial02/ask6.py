import sys, json
from ezr import Tbl, csv, Num


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[1:]


def d2h(t, r):
    tot, n = 0.0, 0
    for y in t.cols.y:
        v = r[y.at]
        if v == "?":
            continue
        tot += abs(y.norm(v) - y.heaven) ** 2
        n += 1
    return (tot / n) ** 0.5 if n else float("inf")


def quote(raw, parsed):
    return parsed if str(parsed) == raw else raw


def analyse(path, a, b):
    t = Tbl(csv(path))
    raws = raw_rows(path)
    ra, rb = t.rows[a], t.rows[b]
    da, db = d2h(t, ra), d2h(t, rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    reasons = []
    goals = []
    for y in t.cols.y:
        va, vb = ra[y.at], rb[y.at]
        if va == "?" or vb == "?" or va == vb:
            continue
        wv, lv = win[y.at], lose[y.at]
        good = (wv < lv) if y.heaven == 0 else (wv > lv)
        goals.append((abs(y.norm(va) - y.norm(vb)), y, good))
    goals.sort(key=lambda z: -z[0])
    xs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        if isinstance(c, Num) and va != "?" and vb != "?":
            d = abs(c.norm(va) - c.norm(vb))
        else:
            d = 1.0
        xs.append((d, c))
    xs.sort(key=lambda z: -z[0])
    chosen = [y for _, y, g in goals if g] + [c for _, c in xs[:3]]
    for c in chosen:
        reasons.append({"column": c.name,
                        "a": quote(raws[a][c.at], ra[c.at]),
                        "b": quote(raws[b][c.at], rb[c.at])})
    return t, better, da, db, reasons, goals


def main(argv):
    a, b = int(argv[2]), int(argv[3])
    t, better, da, db, reasons, goals = analyse(argv[1], a, b)
    w, l = (a, b) if better == "a" else (b, a)
    print("Plan %s (row %d) is better than plan %s (row %d)."
          % (better.upper(), w, "B" if better == "a" else "A", l))
    print("Distance to heaven (0 = ideal) over %s: A=%.4f, B=%.4f"
          % (", ".join(y.name for y in t.cols.y), da, db))
    print("Reasons:")
    for r in reasons:
        print("  %s: plan A has %s, plan B has %s" % (r["column"], r["a"], r["b"]))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
