import sys
from ezr import Tbl, Num, csv


def load(file, picks=None):
    tbl = Tbl(csv(file))
    rows = tbl.rows
    if picks:
        rows = [rows[i] for i in picks if 0 <= i < len(rows)]
    return tbl, rows


def candidates(vals, numeric):
    if not numeric:
        return [(v, v) for v in sorted(set(vals), key=str)]
    d = sorted(set(vals))
    if len(d) > 30:
        d = [d[int(i * (len(d) - 1) / 29)] for i in range(30)]
        d = sorted(set(d))
    return [(d[i], d[j]) for i in range(len(d)) for j in range(i, len(d))]


def analyse(tbl, rows):
    ys = [(tbl.disty(r), i) for i, r in enumerate(rows)]
    order = sorted(ys)
    cut = int(len(rows) * 0.75)
    bad = set(i for _, i in order[cut:])
    B = len(bad)
    R = len(rows) - B
    found = []
    for c in tbl.cols.x:
        numeric = isinstance(c, Num)
        idx = [i for i, r in enumerate(rows) if r[c.at] != "?"]
        vals = [rows[i][c.at] for i in idx]
        if len(set(vals)) < 2:
            continue
        best = None
        for lo, hi in candidates(vals, numeric):
            b = r_ = 0
            for i in idx:
                v = rows[i][c.at]
                if lo <= v <= hi if numeric else v == lo:
                    if i in bad: b += 1
                    else: r_ += 1
            if b + r_ < max(3, 0.05 * len(rows)):
                continue
            pb, pr = b / max(B, 1), r_ / max(R, 1)
            s = pb * pb / (pb + pr + 1e-32)
            if best is None or s > best[0]:
                best = (s, lo, hi, b, r_)
        if best:
            found.append((best, c))
    found.sort(key=lambda t: -t[0][0])
    return found[:6], B, len(rows)


def main():
    file = sys.argv[1]
    picks = [int(a) for a in sys.argv[2:]] or None
    tbl, rows = load(file, picks)
    top, B, n = analyse(tbl, rows)
    import json
    print("Bad plans = worst quarter (%d of %d) by distance to heaven over %s"
          % (B, n, ", ".join(c.name for c in tbl.cols.y)))
    print("What bad plans have in common (most important first):")
    out = []
    for (s, lo, hi, b, r), c in top:
        if isinstance(c, Num):
            print("  %s in %s..%s: %d bad vs %d other rows" % (c.name, lo, hi, b, r))
            out.append({"column": c.name, "lo": lo, "hi": hi})
        else:
            print("  %s = %s: %d bad vs %d other rows" % (c.name, lo, b, r))
            out.append({"column": c.name, "value": lo})
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
