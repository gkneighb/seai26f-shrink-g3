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
        rows = [r for r in reader]
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    # Ignore columns ending in upper-case X
    feats = [h for h in header if h not in goals and not h.endswith("X")
             and h[:1].isupper()]
    # Numeric stats for normalisation
    stats = {}
    for h in feats:
        vals = [to_num(r[idx[h]]) for r in rows if idx[h] < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            stats[h] = (min(vals), max(vals))
    # Weight features by correlation with goals
    goal_vals = []
    for r in rows:
        g = 0.0
        for gh in goals:
            v = to_num(r[idx[gh]]) if idx[gh] < len(r) else None
            g += v if v else 0.0
        goal_vals.append(g)
    weights = {}
    n = len(rows)
    mg = sum(goal_vals) / n if n else 0
    sg = (sum((g - mg) ** 2 for g in goal_vals) / n) ** 0.5 if n else 0
    for h, (lo, hi) in stats.items():
        if hi == lo:
            continue
        xs = []
        for r in rows:
            v = to_num(r[idx[h]]) if idx[h] < len(r) else None
            xs.append(0.0 if v is None else (v - lo) / (hi - lo))
        mx = sum(xs) / n
        sx = (sum((x - mx) ** 2 for x in xs) / n) ** 0.5
        if sx == 0 or sg == 0:
            continue
        cov = sum((x - mx) * (g - mg) for x, g in zip(xs, goal_vals)) / n
        weights[h] = cov / (sx * sg)
    scores = []
    for k, r in enumerate(rows):
        s = 0.0
        for h, w in weights.items():
            lo, hi = stats[h]
            v = to_num(r[idx[h]]) if idx[h] < len(r) else None
            if v is None:
                continue
            s += w * (v - lo) / (hi - lo)
        scores.append((s, k))
    return scores, goals, weights, goal_vals


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, goals, weights, goal_vals = score_rows(header, rows)
    scores.sort(key=lambda t: (-t[0], t[1]))
    top = [k for _, k in scores[:5]]
    print("Smelliest methods (ranked by a correlation-weighted score of code metrics "
          "against the Is_LM+ / Is_FE+ labels):")
    for s, k in scores[:5]:
        print(f"  row {k}: score={s:.3f}, smell labels sum={goal_vals[k]:.0f}")
    top_w = sorted(weights.items(), key=lambda t: -abs(t[1]))[:5]
    print("Most influential metrics:", ", ".join(f"{h} ({w:+.2f})" for h, w in top_w))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
