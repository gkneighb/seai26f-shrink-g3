import sys
import csv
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
    # goals: columns ending with '+'
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    # Rank features by correlation-like separation with the goals
    n = len(rows)
    goal_vals = []
    for r in rows:
        g = 0.0
        for i in goals:
            v = to_num(r[i]) if i < len(r) else None
            g += v if v is not None else 0.0
        goal_vals.append(g)
    cols = {}
    for i in feats:
        cols[i] = [to_num(r[i]) if i < len(r) else None for r in rows]
    weights = {}
    gm = sum(goal_vals) / n if n else 0
    gs = (sum((g - gm) ** 2 for g in goal_vals) / n) ** 0.5 if n else 0
    stats = {}
    for i, c in cols.items():
        vals = [x for x in c if x is not None]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        s = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
        stats[i] = (m, s)
        if s == 0 or gs == 0:
            weights[i] = 0
            continue
        cov = 0.0
        cnt = 0
        for x, g in zip(c, goal_vals):
            if x is not None:
                cov += (x - m) * (g - gm)
                cnt += 1
        weights[i] = cov / cnt / (s * gs) if cnt else 0
    scores = []
    for k in range(n):
        sc = 0.0
        for i, w in weights.items():
            x = cols[i][k]
            m, s = stats[i]
            if x is None or s == 0:
                continue
            sc += w * (x - m) / s
        scores.append(sc)
    return goal_vals, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goal_vals, scores = score_rows(header, rows)
    n = len(rows)
    # primary: actual smell labels (sum of goals), tie-break by model score
    order = sorted(range(n), key=lambda k: (-goal_vals[k], -scores[k]))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            order = [k for k in order if k in sel]
        except ValueError:
            pass
    top = order[:5]
    print("Smelliest methods (row numbers, best first):")
    for k in top:
        print("row %d: smell flags=%g, score=%.3f" % (k, goal_vals[k], scores[k]))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
