import csv
import sys
import json


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    ignore = {h for h in header if h.endswith("X")}
    feats = [h for h in header if h not in goals and h not in ignore and h[:1].isupper()]
    # per-feature stats
    cols = {}
    for h in feats:
        vals = [to_num(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        good = [v for v in vals if v is not None]
        if not good:
            continue
        lo, hi = min(good), max(good)
        cols[h] = (vals, lo, hi)
    # goal labels
    gvals = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = to_num(r[idx[g]]) if idx[g] < len(r) else None
            s += v or 0.0
        gvals.append(s)
    # correlation-based weights from goal sum
    n = len(rows)
    mg = sum(gvals) / n if n else 0
    weights = {}
    norm = {}
    for h, (vals, lo, hi) in cols.items():
        rng = (hi - lo) or 1.0
        nv = [((v - lo) / rng) if v is not None else 0.0 for v in vals]
        norm[h] = nv
        mx = sum(nv) / n
        cov = sum((a - mx) * (b - mg) for a, b in zip(nv, gvals))
        vx = sum((a - mx) ** 2 for a in nv)
        vg = sum((b - mg) ** 2 for b in gvals)
        d = (vx * vg) ** 0.5
        weights[h] = cov / d if d else 0.0
    scores = []
    for i in range(n):
        s = sum(weights[h] * norm[h][i] for h in weights)
        scores.append(s)
    return goals, gvals, scores, weights


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, gvals, scores, weights = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-gvals[i], -scores[i], i))
    # Known smelly rows first; rank by model score within ties
    top = order[:5]
    print("Smelliest methods (row numbers, 0-based), ranked by known smell flags then metric-based score:")
    for i in top:
        print(f"row {i}: smell flags={gvals[i]:.0f} score={scores[i]:.3f}")
    tw = sorted(weights.items(), key=lambda kv: -abs(kv[1]))[:5]
    print("Most smell-correlated metrics:", ", ".join(f"{k} ({w:.2f})" for k, w in tw))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
