import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def near_mean(rows, c, y, v, k):
    cand = [r for r in rows if r[c.at] != "?" and r[y.at] != "?"]
    if not cand:
        return None
    if isnum(v):
        cand = [r for r in cand if isnum(r[c.at])]
        cand.sort(key=lambda r: abs(r[c.at] - v))
        cand = cand[:k]
    else:
        cand = [r for r in cand if r[c.at] == v]
    if not cand:
        return None
    return sum(r[y.at] for r in cand) / len(cand)


def explain(tbl, a, b):
    y = tbl.cols.y[0]
    ra, rb = tbl.rows[a], tbl.rows[b]
    va, vb = ra[y.at], rb[y.at]
    if va == "?" or vb == "?":
        better = "a" if vb == "?" else "b"
    else:
        better = "a" if va <= vb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    sd = y.div() or 1.0
    k = max(5, len(tbl.rows) // 10)
    scored = []
    for c in tbl.cols.x:
        if ra[c.at] == rb[c.at]:
            continue
        mw = near_mean(tbl.rows, c, y, win[c.at], k)
        ml = near_mean(tbl.rows, c, y, lose[c.at], k)
        gap = (ml - mw) / sd if mw is not None and ml is not None else 0.0
        scored.append((gap, c, mw, ml))
    scored.sort(key=lambda p: -p[0])
    supp = [s for s in scored if s[0] > 0][:4]
    if not supp:
        supp = scored[:2]
    return better, va, vb, supp, scored


def main():
    tbl = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    y = tbl.cols.y[0]
    better, va, vb, supp, scored = explain(tbl, a, b)
    ra, rb = tbl.rows[a], tbl.rows[b]
    w, l = (a, b) if better == "a" else (b, a)
    wv, lv = (va, vb) if better == "a" else (vb, va)
    print("Recommendation: launch row %d (%s), not row %d (%s)" % (w, better, l, "b" if better == "a" else "a"))
    print("Past %s: row %d = %s vs row %d = %s (lower is better)" % (y.name, a, va, b, vb))
    if isnum(wv) and isnum(lv) and lv:
        print("Row %d cost %.1f%% less than row %d in its past run" % (w, 100 * (lv - wv) / abs(lv), l))
    print("Across all %d past runs, median bill is about %.4g and mean %.4g" % (
        len(tbl.rows), sorted(r[y.at] for r in tbl.rows if r[y.at] != "?")[len(tbl.rows) // 2], y.mid()))
    print("Settings that differ and why they matter:")
    reasons = []
    for gap, c, mw, ml in supp:
        print("  %s: a=%s, b=%s; similar past runs averaged %s for the chosen value vs %s for the other"
              % (c.name, ra[c.at], rb[c.at],
                 "%.4g" % mw if mw is not None else "n/a",
                 "%.4g" % ml if ml is not None else "n/a"))
        reasons.append({"column": c.name, "a": ra[c.at], "b": rb[c.at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
