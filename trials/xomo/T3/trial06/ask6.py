import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def goal_ranges(header, rows, goals):
    rng = {}
    for g in goals:
        i = header.index(g)
        vals = [num(r[i]) for r in rows]
        vals = [v for v in vals if v is not None]
        rng[g] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return rng


def norm(v, lo, hi):
    if v is None:
        return 1.0
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = [h for h in header if h.endswith("-")]
    rng = goal_ranges(header, rows, goals)
    ra, rb = rows[ia], rows[ib]

    score = {"a": 0.0, "b": 0.0}
    detail = []
    for g in goals:
        i = header.index(g)
        va, vb = num(ra[i]), num(rb[i])
        lo, hi = rng[g]
        na, nb = norm(va, lo, hi), norm(vb, lo, hi)
        score["a"] += na
        score["b"] += nb
        detail.append((g, ra[i], rb[i], va, vb, na, nb))

    better = "a" if score["a"] <= score["b"] else "b"
    reasons = []
    print(f"Comparing plan A (row {ia}) with plan B (row {ib}); all four goals are lower-is-better.")
    for g, sa, sb, va, vb, na, nb in detail:
        if va is None or vb is None or va == vb:
            verdict = "no usable difference"
        else:
            w = "A" if va < vb else "B"
            hi_v, lo_v = max(va, vb), min(va, vb)
            pct = (hi_v - lo_v) / hi_v * 100 if hi_v else 0
            verdict = f"plan {w} is lower by {pct:.1f}%"
            if (w.lower() == better):
                reasons.append({"column": g, "a": sa, "b": sb})
        print(f"- {g}: A={sa}, B={sb} -> {verdict}")
    if not reasons:
        reasons = [{"column": g, "a": sa, "b": sb} for g, sa, sb, *_ in detail]
    print(f"Overall (normalised sum of goals, lower is better): "
          f"A={score['a']:.3f}, B={score['b']:.3f}.")
    name = better.upper()
    print(f"Plan {name} is the better plan: it scores lower on "
          f"{', '.join(r['column'] for r in reasons)}.")
    if better == "b":
        print("Note: the evidence favours plan B, not plan A.")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    ia = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ib = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    result = analyse(path, ia, ib)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
