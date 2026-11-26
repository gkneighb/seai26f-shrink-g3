import sys, json
from ezr import csv, Tbl, Num, keysort


def load(path):
    return Tbl(csv(path))


def pick_bad(t, given):
    rows = t.rows
    if given:
        return {id(rows[i]) for i in given if 0 <= i < len(rows)}
    ranked = keysort(rows, t.Y())
    k = max(1, len(rows) // 3)
    return {id(r) for r in ranked[-k:]}


def best_for(rows, c, bad, base):
    pts = [(r[c.at], id(r) in bad) for r in rows if r[c.at] != "?"]
    if not pts:
        return None
    B = sum(1 for p in pts if p[1]) or 1
    out = None
    if isinstance(c, Num):
        vals = sorted(set(p[0] for p in pts))
        if len(vals) > 20:
            vals = [vals[int(i * (len(vals) - 1) / 19)] for i in range(20)]
            vals = sorted(set(vals))
        for i in range(len(vals)):
            for j in range(i, len(vals)):
                lo, hi = vals[i], vals[j]
                if i == 0 and j == len(vals) - 1:
                    continue
                ins = [p for p in pts if lo <= p[0] <= hi]
                if not ins:
                    continue
                b = sum(1 for p in ins if p[1])
                prec = b / len(ins)
                if prec <= base:
                    continue
                s = prec * (b / B) * (prec - base)
                if out is None or s > out[0]:
                    out = (s, {"column": c.name, "lo": lo, "hi": hi}, prec, len(ins))
    else:
        for v in set(p[0] for p in pts):
            ins = [p for p in pts if p[0] == v]
            b = sum(1 for p in ins if p[1])
            prec = b / len(ins)
            if prec <= base:
                continue
            s = prec * (b / B) * (prec - base)
            if out is None or s > out[0]:
                out = (s, {"column": c.name, "value": v}, prec, len(ins))
    return out


def main():
    path = sys.argv[1]
    given = [int(a) for a in sys.argv[2:]]
    t = load(path)
    bad = pick_bad(t, given)
    base = len(bad) / max(1, len(t.rows))
    found = []
    for c in t.cols.x:
        r = best_for(t.rows, c, bad, base)
        if r:
            found.append(r)
    found.sort(key=lambda r: -r[0])
    found = found[:6]
    print("Bad plans: %d of %d rows (base rate %.2f)" % (len(bad), len(t.rows), base))
    print("Factors most common among the bad plans:")
    for s, f, prec, n in found:
        print("  %s -> %.0f%% bad among %d matching rows" % (json.dumps(f), prec * 100, n))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in found]}))


if __name__ == "__main__":
    main()
