import sys
import json

from ask1 import load, goal_indexes, score_rows
from ask2 import num, feature_indexes


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx <= 0 or sy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def explain(header, rows, fi, sc, win, lose):
    out = []
    for i in fi:
        if i >= len(rows[win]) or i >= len(rows[lose]):
            continue
        vw, vl = rows[win][i].strip(), rows[lose][i].strip()
        if vw in ("?", "") or vl in ("?", "") or vw == vl:
            continue
        if header[i][:1].isupper():
            pw, pl = num(vw), num(vl)
            if pw is None or pl is None:
                continue
            xs, ys = [], []
            for n, d in sc.items():
                if i < len(rows[n]):
                    x = num(rows[n][i])
                    if x is not None:
                        xs.append(x)
                        ys.append(d)
            if not xs:
                continue
            c = pearson(xs, ys)
            rg = max(xs) - min(xs)
            if rg <= 0 or c == 0 or (pw - pl) * c >= 0:
                continue
            out.append((abs(c) * abs(pw - pl) / rg, i,
                        "%s is %s in the favoured plan vs %s (%s values go with %s overall score)"
                        % (header[i], vw, vl, "lower" if pw < pl else "higher",
                           "better" )))
        else:
            def mean_for(v):
                ds = [d for n, d in sc.items()
                      if i < len(rows[n]) and rows[n][i].strip() == v]
                return (sum(ds) / len(ds), len(ds)) if ds else (None, 0)
            mw, cw = mean_for(vw)
            ml, cl = mean_for(vl)
            if mw is None or ml is None or mw >= ml:
                continue
            out.append((ml - mw, i,
                        "%s = %s (typical score %.3f over %d plans) vs %s (%.3f over %d plans)"
                        % (header[i], vw, mw, cw, vl, ml, cl)))
    out.sort(key=lambda t: -t[0])
    return out


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    scored, gi, data = score_rows(header, rows)
    sc = {n: d for d, n in scored}
    sa, sb = sc.get(a), sc.get(b)
    if sa is None and sb is None:
        better = "a"
    elif sa is None:
        better = "b"
    elif sb is None:
        better = "a"
    else:
        better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    print("Comparing plan A (row %d) with plan B (row %d)." % (a, b))
    if sa is not None and sb is not None:
        print("Distance to ideal over all goals (0 is best): A=%.3f, B=%.3f." % (sa, sb))
    print("Recommended: plan %s (row %d)." % (better.upper(), win))

    reasons = []
    names = {"a": "A", "b": "B"}
    print("Goal outcomes (lower is better):")
    for i in gi:
        va, vb = rows[a][i], rows[b][i]
        pa, pb = num(va), num(vb)
        if pa is None or pb is None:
            continue
        vw, vl = (pa, pb) if better == "a" else (pb, pa)
        if vw < vl:
            print("  %s: plan %s has %s against %s - lower, so better."
                  % (header[i], names[better], rows[win][i].strip(), rows[lose][i].strip()))
            reasons.append({"column": header[i], "a": va, "b": vb})
        elif vw > vl:
            print("  %s: plan %s is worse (%s vs %s), a trade-off we accept."
                  % (header[i], names[better], rows[win][i].strip(), rows[lose][i].strip()))
    fi = feature_indexes(header, gi)
    ex = explain(header, rows, fi, sc, win, lose)[:5]
    if ex:
        print("Plan settings that favour the recommended plan:")
    for _, i, text in ex:
        print("  " + text)
        reasons.append({"column": header[i], "a": rows[a][i], "b": rows[b][i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
