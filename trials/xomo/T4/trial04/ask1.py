import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def goal_columns(header):
    # goals: trailing '-' (minimise) or '+' (maximise); skip ignored columns ending in 'X'
    goals = []
    for i, h in enumerate(header):
        if h.endswith("-"):
            goals.append((i, -1))
        elif h.endswith("+"):
            goals.append((i, 1))
    return goals


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    goals = goal_columns(header)
    vals = {}
    for r in candidates:
        row = data[r]
        vals[r] = [to_num(row[i]) if i < len(row) else None for i, _ in goals]
    norm = []
    for k, (i, sign) in enumerate(goals):
        col = [vals[r][k] for r in candidates if vals[r][k] is not None]
        lo, hi = (min(col), max(col)) if col else (0.0, 1.0)
        norm.append((lo, hi))
    scores = {}
    for r in candidates:
        tot = 0.0
        for k, (i, sign) in enumerate(goals):
            v = vals[r][k]
            lo, hi = norm[k]
            if v is None:
                d = 1.0
            else:
                x = (v - lo) / (hi - lo) if hi > lo else 0.0
                d = x if sign < 0 else 1 - x
            tot += d * d
        scores[r] = (tot / max(len(goals), 1)) ** 0.5
    return scores, vals, goals


def main():
    path = sys.argv[1]
    header, data = load(path)
    if len(sys.argv) > 2:
        cands = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    n = int(p)
                except ValueError:
                    continue
                if 0 <= n < len(data):
                    cands.append(n)
    else:
        cands = list(range(len(data)))
    if not cands:
        cands = list(range(len(data)))
    scores, vals, goals = score_rows(header, data, cands)
    ranked = sorted(cands, key=lambda r: (scores[r], r))
    best = ranked[:5]
    print("Best plans (lowest normalised distance to ideal on effort, months, defects, risks):")
    for r in best:
        parts = ", ".join(
            f"{header[i]}={vals[r][k]}" for k, (i, _) in enumerate(goals)
        )
        print(f"row {r}: score={scores[r]:.4f}  {parts}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
