import sys
import json

from ask1 import load, num, score_rows
from ask5 import analyze


def goal_sum(row, gidx):
    vals = [num(row[i]) if i < len(row) and row[i] != "?" else None for i in gidx]
    if all(v is None for v in vals):
        return None
    return sum(v for v in vals if v is not None)


def explain(header, rows, a, b):
    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    scores, _, idx, data = score_rows(header, rows)
    ga = goal_sum(rows[a], gidx)
    gb = goal_sum(rows[b], gidx)
    if ga is not None and gb is not None and ga != gb:
        better = "a" if ga > gb else "b"
    else:
        better = "a" if scores[a] >= scores[b] else "b"

    cols = [h for h in header if h not in goals and h[:1].isupper() and not h.endswith("X")]
    cands, _, base, n = analyze(header, rows)
    factor_cols = [c[1] for c in cands]

    def val(r, h):
        i = header.index(h)
        return rows[r][i] if i < len(rows[r]) else "?"

    def spread(h):
        i = header.index(h)
        v = [num(r[i]) for r in rows if i < len(r) and r[i] != "?"]
        v = [x for x in v if x is not None]
        return (max(v) - min(v)) if v else 0.0

    def diff(h):
        x, y = num(val(a, h)), num(val(b, h))
        if x is None or y is None:
            return 0.0
        s = spread(h)
        return abs(x - y) / s if s > 0 else 0.0

    chosen = [h for h in factor_cols if diff(h) > 0]
    rest = sorted((h for h in cols if h not in chosen and diff(h) > 0),
                  key=lambda h: -diff(h))
    chosen = (chosen + rest)[:6]

    print(f"Row {a} vs row {b}: row {better} is the better one (smellier, higher goal).")
    for g in goals:
        print(f"{g}: row {a}={val(a, g)}, row {b}={val(b, g)}")
    print(f"Model score: row {a}={scores[a]:.3f}, row {b}={scores[b]:.3f}")
    print("Metrics that differ most (what the author can act on):")
    for h in chosen:
        print(f"  {h}: row {a}={val(a, h)}, row {b}={val(b, h)}")
    reasons = [{"column": h, "a": val(a, h), "b": val(b, h)} for h in chosen]
    return better, reasons


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = explain(header, rows, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
