import sys
import json

from ask1 import load, to_num, score_rows
from ask5 import analyse


def explain(header, rows, a, b):
    idx = {h: i for i, h in enumerate(header)}
    scores = score_rows(header, rows)
    sa, sb = scores[a], scores[b]
    better = "a" if (sa[0], sa[1]) >= (sb[0], sb[1]) else "b"

    results, total, pos = analyse(header, rows)
    ra, rb = rows[a], rows[b]

    def raw(r, col):
        i = idx[col]
        return r[i] if i < len(r) else ""

    reasons = []
    seen = set()
    notes = []
    for (score, lo, hi, p, rec, cnt), f in results:
        va, vb = raw(ra, f), raw(rb, f)
        if va == vb or f in seen:
            continue
        seen.add(f)
        reasons.append({"column": f, "a": va, "b": vb})
        na, nb = to_num(va), to_num(vb)
        ina = na is not None and lo <= na <= hi
        inb = nb is not None and lo <= nb <= hi
        notes.append(f"  {f}: a={va}, b={vb}; risky range [{lo:g}, {hi:g}] "
                     f"({p:.0%} smelly) -> a {'in' if ina else 'outside'}, "
                     f"b {'in' if inb else 'outside'}")
        if len(reasons) >= 5:
            break
    if not reasons:
        for f in ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
                  "MAXNESTING_method", "CC_method"]:
            if f in idx and raw(ra, f) != raw(rb, f):
                reasons.append({"column": f, "a": raw(ra, f), "b": raw(rb, f)})
                notes.append(f"  {f}: a={raw(ra, f)}, b={raw(rb, f)}")
            if len(reasons) >= 5:
                break
    return better, sa, sb, reasons, notes


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, sa, sb, reasons, notes = explain(header, rows, a, b)
    print(f"Row a={a}: smells flagged={int(sa[0])}, complexity score={sa[1]:.3f}")
    print(f"Row b={b}: smells flagged={int(sb[0])}, complexity score={sb[1]:.3f}")
    print(f"Row {a if better == 'a' else b} is the smellier method (the one more "
          "worth flagging). Metrics the author can act on:")
    for n in notes:
        print(n)
    print("Reduce these metrics (split the method, move logic closer to the data "
          "it uses, flatten nesting) to remove the smell.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
