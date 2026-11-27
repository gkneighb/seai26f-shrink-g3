import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def corr(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sqrt(sum((x - mx) ** 2 for x in xs))
    sy = sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def explain(tbl, win, lose):
    y = tbl.cols.y[0]
    rows = [r for r in tbl.rows if r[y.at] != "?"]
    sd = y.div() + 1e-32
    out = []
    for c in tbl.cols.x:
        w, l = win[c.at], lose[c.at]
        if w == l:
            continue
        pairs = [(r[c.at], r[y.at]) for r in rows if r[c.at] != "?"]
        if isinstance(c, Num) and w != "?" and l != "?":
            r = corr([p[0] for p in pairs], [p[1] for p in pairs])
            gap = abs(c.norm(w) - c.norm(l))
            helps = r * (w - l) < 0
            score = abs(r) * gap
        else:
            def m(v):
                t = [p[1] for p in pairs if p[0] == v]
                return sum(t) / len(t) if t else None
            mw, ml = m(w), m(l)
            if mw is None or ml is None:
                helps, score = False, 0.0
            else:
                helps = mw < ml
                score = abs(mw - ml) / sd
        out.append((helps, score, c.name, c.at))
    out.sort(key=lambda t: (not t[0], -t[1]))
    return out


def main(argv):
    tbl = load(argv[1])
    a, b = int(argv[2]), int(argv[3])
    y = tbl.cols.y[0]
    ra, rb = tbl.rows[a], tbl.rows[b]
    va, vb = ra[y.at], rb[y.at]
    better = "a" if va <= vb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wi, lo = (a, b) if better == "a" else (b, a)
    exps = explain(tbl, win, lose)
    chosen = [e for e in exps if e[0]][:3] or exps[:3]
    pct = 100 * (lose[y.at] - win[y.at]) / (abs(lose[y.at]) + 1e-32)
    print("Launch row %d, not row %d." % (wi, lo))
    print("Bill (%s): row %d = %s vs row %d = %s, %.1f%% cheaper "
          "(overall mean %.4g, sd %.4g)."
          % (y.name, wi, win[y.at], lo, lose[y.at], pct, y.mid(), y.div()))
    reasons = [{"column": y.name, "a": va, "b": vb}]
    for helps, s, name, at in chosen:
        print("%s: row %d uses %s, row %d uses %s (%s; effect score %.2f)"
              % (name, a, ra[at], b, rb[at],
                 "tends to lower the bill" if helps else "weak/mixed evidence", s))
        reasons.append({"column": name, "a": ra[at], "b": rb[at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
