import sys
import json
import math

from ask1 import load, to_num
from ask2 import feature_stats, vec, predict

GOAL = "Aws-theano-"


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def run(path, a, b):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    if not (0 <= a < len(rows) and 0 <= b < len(rows)):
        print("Row number out of range.")
        print("RESULT " + json.dumps({"better": "a", "reasons": []}))
        return

    known = []
    for i, r in enumerate(rows):
        if i in (a, b):
            continue
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            known.append((i, g))

    stats = feature_stats(rows, feats, [i for i, _ in known]) if known else {}

    def bill(i):
        g = to_num(rows[i][gi]) if gi < len(rows[i]) else None
        if g is not None:
            return g, False
        if known and stats:
            tv = [vec(rows[j], stats) for j, _ in known]
            return predict(tv, [y for _, y in known], vec(rows[i], stats)), True
        return float("inf"), True

    ba, pa = bill(a)
    bb, pb = bill(b)
    better = "a" if ba <= bb else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    def fmt(v, p):
        return f"{v:.4g}" + (" (predicted)" if p else " (actual)")

    print(f"Row a ({a}): bill {fmt(ba, pa)}")
    print(f"Row b ({b}): bill {fmt(bb, pb)}")
    if ba != bb and math.isfinite(ba) and math.isfinite(bb):
        hi = max(ba, bb)
        lo = min(ba, bb)
        pct = (hi - lo) / hi * 100 if hi else 0
        print(f"Launch row {better}: about {pct:.1f}% cheaper than the alternative.")
    else:
        print(f"Launch row {better}.")

    # Which differing knobs are associated with a lower bill in the data
    scored = []
    for k in feats:
        va_s = rows[a][k] if k < len(rows[a]) else ""
        vb_s = rows[b][k] if k < len(rows[b]) else ""
        va, vb = to_num(va_s), to_num(vb_s)
        if va is None or vb is None or va == vb:
            continue
        xs, ys = [], []
        for i, g in known:
            if k < len(rows[i]):
                x = to_num(rows[i][k])
                if x is not None:
                    xs.append(x)
                    ys.append(g)
        if len(xs) < 5:
            continue
        c = pearson(xs, ys)
        mx = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - mx) ** 2 for x in xs) / len(xs))
        if sd == 0:
            continue
        xw = to_num(rows[win][k])
        xl = to_num(rows[lose][k])
        contrib = c * (xw - xl) / sd
        scored.append((contrib, k, c))

    helpful = sorted([s for s in scored if s[0] < 0], key=lambda t: t[0])[:4]
    reasons = []
    print("Knobs that differ and favour the chosen config (based on trend across known runs):")
    for contrib, k, c in helpful:
        h = header[k]
        reasons.append({"column": h, "a": rows[a][k], "b": rows[b][k]})
        trend = "higher values tend to cost more" if c > 0 else "higher values tend to cost less"
        print(f"  {h}: a={rows[a][k]}, b={rows[b][k]} ({trend}, corr={c:.2f})")
    if not reasons:
        print("  No differing knob clearly explains the gap; the decision rests on the bill itself.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
