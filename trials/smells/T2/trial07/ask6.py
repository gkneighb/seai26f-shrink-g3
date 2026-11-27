import sys
import json

from ask1 import load, num, GOALS, SMELL_FEATURES, score_rows
from ask2 import to_num, is_missing


def parse_rows(args, n):
    sel = []
    for a in args:
        for p in a.replace(",", " ").split():
            if p.isdigit() and int(p) < n:
                sel.append(int(p))
    return sel


def explain(path, a, b):
    header, rows = load(path)
    scores = score_rows(header, rows, [a, b])
    better = "a" if scores[a] >= scores[b] else "b"
    idx = {h: i for i, h in enumerate(header)}
    gidx = [idx[g] for g in GOALS if g in idx]

    diffs = []
    for j, h in enumerate(header):
        if j in gidx or not h or not h[0].isupper() or h.endswith("X"):
            continue
        vals = [to_num(r[j]) for r in rows if j < len(r) and not is_missing(r[j])]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            continue
        ra, rb = rows[a], rows[b]
        va = to_num(ra[j]) if j < len(ra) and not is_missing(ra[j]) else None
        vb = to_num(rb[j]) if j < len(rb) and not is_missing(rb[j]) else None
        if va is None or vb is None or va == vb:
            continue
        d = abs(va - vb) / (hi - lo)
        if h in SMELL_FEATURES:
            d *= 1.5
        diffs.append((d, h, j))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    names = {"a": a, "b": b}
    ra, rb = rows[a], rows[b]
    print("Comparing row %d (a) and row %d (b)." % (a, b))
    for tag, k in (("a", a), ("b", b)):
        flags = ", ".join("%s=%s" % (g, rows[k][idx[g]]) for g in GOALS if g in idx)
        print("  row %d (%s): %s" % (k, tag, flags))
    print("Row %s (row %d) is the smellier one and is the one more likely to be flagged."
          % (better, names[better]))
    print("What differs most, and what the author can act on:")
    reasons = []
    for d, h, j in top:
        va, vb = ra[j], rb[j]
        print("  %s: a=%s, b=%s" % (h, va, vb))
        reasons.append({"column": h, "a": va, "b": vb})
    print("Reduce size, complexity, and foreign-data access (e.g. LOC, CYCLO, "
          "ATFD, FDP) toward the lower-scoring method's values to avoid the flag.")
    return {"better": better, "reasons": reasons}


def main():
    if len(sys.argv) < 4:
        print("usage: script <csv> <row a> <row b>")
        return
    header, rows = load(sys.argv[1])
    sel = parse_rows(sys.argv[2:], len(rows))
    if len(sel) < 2:
        print("need two valid row numbers")
        return
    res = explain(sys.argv[1], sel[0], sel[1])
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
