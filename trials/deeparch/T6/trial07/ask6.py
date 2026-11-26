import sys, json
from ezr import Tbl, csv


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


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


def main(path, picks):
    tbl = Tbl(csv(path))
    a, b = int(picks[0]), int(picks[1])
    ycol = tbl.cols.y[0]
    ra, rb = tbl.rows[a], tbl.rows[b]
    ya, yb = ra[ycol.at], rb[ycol.at]
    ya_n = ya if is_num(ya) else float("inf")
    yb_n = yb if is_num(yb) else float("inf")
    better = "a" if ya_n <= yb_n else "b"
    labelled = [r for r in tbl.rows if is_num(r[ycol.at])]
    scored = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        pairs = [(r[c.at], r[ycol.at]) for r in labelled if is_num(r[c.at])]
        if is_num(va) and is_num(vb) and pairs:
            xs = [p[0] for p in pairs]
            rng = (max(xs) - min(xs)) or 1.0
            s = abs(corr(xs, [p[1] for p in pairs])) * abs(va - vb) / rng
            s += 1e-9 * abs(va - vb) / rng
        else:
            s = 0.5
        scored.append((s, c.name, va, vb))
    scored.sort(key=lambda t: -t[0])
    top = scored[:5]
    print("Row %d bill=%s vs row %d bill=%s" % (a, ya, b, yb))
    print("Launch row %s: it has the lower predicted/recorded training bill."
          % (a if better == "a" else b))
    print("Settings that differ most in their link to the bill:")
    for s, name, va, vb in top:
        print("%s: row %d = %s, row %d = %s" % (name, a, va, b, vb))
    reasons = [{"column": n, "a": va, "b": vb} for _, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
