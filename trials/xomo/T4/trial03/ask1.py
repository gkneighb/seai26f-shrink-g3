import csv
import sys
import math
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if any(c.strip() for c in r)]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, rows):
    gi = goal_indices(header)
    vals = {}
    for n, r in enumerate(rows):
        v = []
        for i in gi:
            x = to_float(r[i]) if i < len(r) else None
            v.append(x)
        if all(x is not None for x in v):
            vals[n] = v
    lo = [min(v[k] for v in vals.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(gi))]
    scores = {}
    for n, v in vals.items():
        d = 0.0
        for k, i in enumerate(gi):
            span = hi[k] - lo[k]
            z = (v[k] - lo[k]) / span if span > 0 else 0.0
            if header[i].endswith("+"):
                z = 1 - z
            d += z * z
        scores[n] = math.sqrt(d / len(gi))
    return gi, vals, scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, vals, scores = score_rows(header, rows)
    cand = list(scores)
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    want.add(int(p))
                except ValueError:
                    pass
        cand = [n for n in cand if n in want] or cand
    cand.sort(key=lambda n: (scores[n], n))
    best = cand[:5]
    print("Best plans (closest to ideal on effort, months, defects, risk; all normalized, lower is better):")
    for n in best:
        g = ", ".join(f"{header[i]}={vals[n][k]:g}" for k, i in enumerate(gi))
        print(f"row {n}: distance={scores[n]:.4f}  {g}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
