import sys
import json
import math

from ask1 import load, rank, to_num
from ask2 import input_columns, cell


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def explain(path, a, b, maxr=4):
    header, rows = load(path)
    goals, scored = rank(header, rows)
    score = {idx: d for d, idx, _ in scored}
    gv = {idx: v for _, idx, v in scored}
    sa, sb = score.get(a), score.get(b)
    if sa is None and sb is None:
        better = "a"
    elif sb is None:
        better = "a"
    elif sa is None:
        better = "b"
    else:
        better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    ins = input_columns(header, goals)
    sstd = 0.0
    if score:
        m = sum(score.values()) / len(score)
        sstd = math.sqrt(sum((s - m) ** 2 for s in score.values()) / len(score))
    cands = []
    for i, isnum in ins:
        name = header[i].strip()
        xw, xl = cell(rows[win], i), cell(rows[lose], i)
        if xw in ("?", "") or xl in ("?", "") or xw == xl:
            continue
        contrib = 0.0
        if isnum:
            pts = []
            for idx, s in score.items():
                v = to_num(cell(rows[idx], i))
                if v is not None:
                    pts.append((v, s))
            if not pts:
                continue
            vals = [p[0] for p in pts]
            span = max(vals) - min(vals)
            vw, vl = to_num(xw), to_num(xl)
            if vw is None or vl is None or not span:
                continue
            c = corr(vals, [p[1] for p in pts])
            contrib = -c * (vw - vl) / span
        else:
            def cm(cat):
                l = [s for idx, s in score.items() if cell(rows[idx], i) == cat]
                return sum(l) / len(l) if l else None
            mw, ml = cm(xw), cm(xl)
            if mw is None or ml is None or not sstd:
                continue
            contrib = (ml - mw) / sstd
        if contrib > 0:
            cands.append((contrib, name, cell(rows[a], i), cell(rows[b], i)))
    cands.sort(key=lambda t: -t[0])
    return header, goals, better, sa, sb, gv.get(a), gv.get(b), cands[:maxr]


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> a b")
        return
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, goals, better, sa, sb, ga, gb, reasons = explain(sys.argv[1], a, b)
    w = a if better == "a" else b
    print("Recommended: plan %s (row %d)." % (better.upper(), w))
    if sa is not None and sb is not None:
        print("Distance from the ideal (0 = best): row %d = %.4f, row %d = %.4f." % (a, sa, b, sb))
    if ga and gb:
        for k, (_, name, _) in enumerate(goals):
            print("  %s: row %d = %g, row %d = %g (lower is better)" % (name, a, ga[k], b, gb[k]))
    print("Main input differences favouring the recommended plan:")
    for _, name, va, vb in reasons:
        print("  %s: row %d has %s, row %d has %s" % (name, a, va, b, vb))
    out = {"better": better,
           "reasons": [{"column": n, "a": va, "b": vb} for _, n, va, vb in reasons]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
