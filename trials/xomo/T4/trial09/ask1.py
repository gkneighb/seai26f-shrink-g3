import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def analyze(path, subset=None):
    header, rows = load(path)
    goals = []
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, -1 if h.endswith("-") else 1))
    n = len(rows)
    vals = []
    for r in rows:
        v = []
        for i, d in goals:
            try:
                v.append(float(r[i]))
            except (ValueError, IndexError):
                v.append(None)
        vals.append(v)
    # normalise each goal to 0..1 where 0 is best
    norm = [[None] * len(goals) for _ in range(n)]
    for j, (i, d) in enumerate(goals):
        col = [vals[k][j] for k in range(n) if vals[k][j] is not None]
        if not col:
            continue
        lo, hi = min(col), max(col)
        span = (hi - lo) or 1.0
        for k in range(n):
            x = vals[k][j]
            if x is None:
                norm[k][j] = 1.0
            else:
                z = (x - lo) / span
                norm[k][j] = z if d == -1 else 1 - z
    # distance to the ideal point (lower is better)
    scores = []
    for k in range(n):
        s = (sum(x * x for x in norm[k]) / len(goals)) ** 0.5
        scores.append((s, k))
    scores.sort()
    best = [k for _, k in scores[:5]]
    print("Top plans (row number: normalised distance to ideal, 0 is best):")
    for s, k in scores[:5]:
        desc = ", ".join(f"{header[i]}={rows[k][i]}" for i, _ in goals)
        print(f"  row {k}: {s:.3f}  {desc}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    analyze(sys.argv[1])
