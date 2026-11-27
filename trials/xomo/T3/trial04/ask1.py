import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, rows, subset=None):
    goal_idx = [i for i, h in enumerate(header)
                if h.strip().endswith("-") and h.strip()[0].isupper()]
    cand = range(len(rows)) if subset is None else [r for r in subset if 0 <= r < len(rows)]
    vals = {}
    for r in cand:
        row = rows[r]
        v = []
        for i in goal_idx:
            x = to_num(row[i]) if i < len(row) else None
            v.append(x)
        if all(x is not None for x in v):
            vals[r] = v
    if not vals:
        return [], goal_idx, {}
    lo = [min(v[k] for v in vals.values()) for k in range(len(goal_idx))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(goal_idx))]
    scores = {}
    for r, v in vals.items():
        s = 0.0
        for k, x in enumerate(v):
            span = hi[k] - lo[k]
            n = (x - lo[k]) / span if span > 0 else 0.0
            s += n * n
        scores[r] = (s / len(goal_idx)) ** 0.5
    order = sorted(scores, key=lambda r: (scores[r], r))
    return order, goal_idx, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(a) for a in sys.argv[2:]]
        except ValueError:
            subset = None
    order, goal_idx, scores = rank(header, rows, subset)
    top = order[:5]
    print("Best plans: distance to ideal (0 = best on all of effort, months, defects, risk)")
    print("row\tscore\t" + "\t".join(header[i] for i in goal_idx))
    for r in top:
        print(f"{r}\t{scores[r]:.4f}\t" + "\t".join(rows[r][i] for i in goal_idx))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
