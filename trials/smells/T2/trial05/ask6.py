import sys
import json
from ask1 import load, score_rows
from ask2 import val, is_missing
from ask5 import best_for_column


def ranked_columns(header, rows):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    use = [r for r in rows if goals and all(g < len(r) and not is_missing(r[g]) for g in goals)]
    y = [1 if any(val(r[g]) >= 1 for g in goals) else 0 for r in use]
    res = []
    for i in feats:
        vals = [val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for r in use]
        b = best_for_column(vals, y) if use else None
        if b:
            res.append((b[0], i))
    res.sort(key=lambda t: -t[0])
    return res


def raw(rows, n, i):
    r = rows[n]
    return r[i] if i < len(r) else "?"


def explain(header, rows, a, b):
    sc = score_rows(header, rows)
    sa, sb = sc[a], sc[b]
    better = "a" if (sa[0], sa[1]) >= (sb[0], sb[1]) else "b"
    reasons = []
    for gain, i in ranked_columns(header, rows):
        va, vb = raw(rows, a, i), raw(rows, b, i)
        if va == vb:
            continue
        reasons.append({"column": header[i], "a": va, "b": vb})
        if len(reasons) >= 5:
            break
    return better, reasons, sa, sb


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, sa, sb = explain(header, rows, a, b)
    w, o = (a, b) if better == "a" else (b, a)
    print(f"Row {w} is the stronger smell candidate compared with row {o} "
          f"(known smell flags: a={int(sa[0])}, b={int(sb[0])}; "
          f"size/complexity/coupling heuristic: a={sa[1]:.3f}, b={sb[1]:.3f}).")
    print("Metrics that most distinguish smelly methods, and how the two rows differ:")
    for r in reasons:
        print(f"  {r['column']}: row {a} = {r['a']}, row {b} = {r['b']}")
    print("To act: reduce method length, complexity, nesting and the use of foreign data/classes in the flagged method.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
