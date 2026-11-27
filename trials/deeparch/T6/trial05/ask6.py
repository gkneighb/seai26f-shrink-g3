import sys, json
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def bill(tbl, r):
    v = r[tbl.cols.y[0].at]
    return float("inf") if v == "?" else v


def main(argv):
    tbl = load(argv[0])
    ia, ib = int(argv[1]), int(argv[2])
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    ba, bb = bill(tbl, ra), bill(tbl, rb)
    better = "a" if ba <= bb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    yat = tbl.cols.y[0].at
    gname = tbl.cols.names[yat]

    scored = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        pairs = [(r[c.at], r[yat]) for r in tbl.rows
                 if r[c.at] != "?" and r[yat] != "?"]
        numeric = all(isinstance(p[0], (int, float)) and not isinstance(p[0], bool)
                      for p in pairs) and pairs
        strength, agrees = 0.0, False
        if numeric and va != "?" and vb != "?":
            rho = corr([p[0] for p in pairs], [p[1] for p in pairs])
            strength = abs(rho)
            # winner's value moves bill the right way?
            step = win[c.at] - lose[c.at]
            agrees = (rho * step) < 0
        scored.append((agrees, strength, c))
    scored.sort(key=lambda t: (not t[0], -t[1]))
    chosen = [t for t in scored if t[0] and t[1] > 0.05][:4]
    if not chosen:
        chosen = scored[:3]

    print("Launch row %d, not row %d: predicted/recorded %s is %s vs %s (lower is cheaper)."
          % (ia if better == "a" else ib, ib if better == "a" else ia,
             gname, ba if better == "a" else bb, bb if better == "a" else ba))
    reasons = []
    for agrees, strength, c in chosen:
        name = tbl.cols.names[c.at]
        print("  %s: a=%s, b=%s (corr strength with bill %.2f)"
              % (name, ra[c.at], rb[c.at], strength))
        reasons.append({"column": name, "a": ra[c.at], "b": rb[c.at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1:])
