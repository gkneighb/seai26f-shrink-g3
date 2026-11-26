import sys
import json
from ezr import Tbl, Num, csv


def candidates(c, rows):
    vals = sorted({r[c.at] for r in rows if r[c.at] != "?"})
    if not vals:
        return []
    if not isinstance(c, Num):
        return [("v", v, v) for v in vals]
    if len(vals) > 12:
        n = len(vals)
        vals = sorted({vals[min(n - 1, int(n * k / 10))] for k in range(11)}
                      | {vals[-1]})
    out = []
    for i in range(len(vals)):
        for j in range(i, len(vals)):
            out.append(("r", vals[i], vals[j]))
    return out


def inside(c, cand, x):
    if x == "?":
        return False
    kind, lo, hi = cand
    return lo <= x <= hi if kind == "r" else x == lo


def analyze(tbl):
    d = tbl.Y()
    rows = [r for r in tbl.rows
            if all(r[y.at] != "?" for y in tbl.cols.y)]
    if len(rows) < 4:
        return [], 0, 0
    ds = [(d(r), r) for r in rows]
    srt = sorted(x[0] for x in ds)
    thr = srt[int(0.75 * (len(srt) - 1))]
    bad = [r for dv, r in ds if dv > thr]
    if not bad:
        bad = [r for dv, r in ds if dv >= thr]
    badids = {id(r) for r in bad}
    base = len(bad) / len(rows)
    found = []
    for c in tbl.cols.x:
        best = None
        for cand in candidates(c, rows):
            hit = [r for r in rows if inside(c, cand, r[c.at])]
            if len(hit) < max(3, 0.05 * len(rows)):
                continue
            nb = sum(1 for r in hit if id(r) in badids)
            prec = nb / len(hit)
            rec = nb / len(bad)
            if prec < base * 1.2:
                continue
            score = prec * rec * (prec - base) / (1 - base + 1e-9) \
                if base < 1 else prec * rec
            score = (prec - base) * rec ** 0.5
            if best is None or score > best[0]:
                best = (score, c.name, cand, prec, rec, len(hit))
        if best:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return found[:6], base, len(rows)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    found, base, n = analyze(tbl)
    print("Bad plans = worst quarter by distance to heaven over",
          [c.name for c in tbl.cols.y], "(%d plans, base rate %.2f)"
          % (n, base))
    factors = []
    for score, name, cand, prec, rec, size in found:
        kind, lo, hi = cand
        if kind == "v" or lo == hi:
            factors.append({"column": name, "value": lo})
            desc = "%s = %s" % (name, lo)
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            desc = "%s in %s..%s" % (name, lo, hi)
        print("%-28s bad rate %.2f (n=%d), covers %.0f%% of bad plans"
              % (desc, prec, size, 100 * rec))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
