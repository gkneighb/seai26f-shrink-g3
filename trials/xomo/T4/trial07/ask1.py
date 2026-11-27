import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data):
    gi = goal_indices(header)
    vals = {}
    for n, r in enumerate(data):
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
        norm = [(v[k] - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k in range(len(gi))]
        scores[n] = (sum(x * x for x in norm) / len(norm)) ** 0.5
    return gi, vals, scores


def main():
    header, data = load(sys.argv[1])
    gi, vals, scores = score_rows(header, data)
    ranked = sorted(scores, key=lambda n: (scores[n], n))
    best = ranked[:5]
    print("Best plans: lowest normalised distance to the ideal point (0 = best on all of "
          + ", ".join(header[i] for i in gi) + ")")
    for n in best:
        g = ", ".join(f"{header[i]}={vals[n][k]:g}" for k, i in enumerate(gi))
        print(f"row {n}: score={scores[n]:.4f}  {g}")
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    for n in extra:
        if n in scores:
            print(f"requested row {n}: score={scores[n]:.4f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
