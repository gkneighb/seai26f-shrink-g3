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
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    # Normalise features to [0,1]; heuristic smell score
    cols = {}
    for i in feats:
        vals = [to_num(r[i]) if i < len(r) else None for r in rows]
        nums = [v for v in vals if v is not None]
        lo = min(nums) if nums else 0
        hi = max(nums) if nums else 1
        cols[i] = (vals, lo, hi if hi > lo else lo + 1)
    # Weighted by correlation with goals (if labels present)
    goal_vals = []
    for r in rows:
        g = 0.0
        for i in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v:
                g += v
        goal_vals.append(g)
    n = len(rows)
    mg = sum(goal_vals) / n if n else 0
    weights = {}
    for i in feats:
        vals, lo, hi = cols[i]
        xs = [((v - lo) / (hi - lo)) if v is not None else 0.0 for v in vals]
        mx = sum(xs) / n
        cov = sum((x - mx) * (g - mg) for x, g in zip(xs, goal_vals))
        vx = sum((x - mx) ** 2 for x in xs)
        vg = sum((g - mg) ** 2 for g in goal_vals)
        weights[i] = cov / ((vx * vg) ** 0.5) if vx > 0 and vg > 0 else 0.0
    scores = []
    for k in range(n):
        s = 0.0
        for i in feats:
            vals, lo, hi = cols[i]
            v = vals[k]
            if v is None:
                continue
            s += weights[i] * (v - lo) / (hi - lo)
        scores.append(s)
    return scores, goal_vals


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, goal_vals = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda k: (-goal_vals[k], -scores[k], k))
    # Rank by combined: both smells first, then score
    top = order[:5]
    print("Smelliest methods (row numbers, 0-based), ranked by smell labels then metric-based score:")
    for k in top:
        print(f"row {k}: smell_flags={goal_vals[k]:.0f} score={scores[k]:.3f}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
