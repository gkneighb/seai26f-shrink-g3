import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and h[:1].isupper()]


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, data, subset=None):
    gi = goal_indices(header)
    cand = []
    for n, r in enumerate(data):
        if subset is not None and n not in subset:
            continue
        vals = [to_num(r[i]) if i < len(r) else None for i in gi]
        if any(v is None for v in vals):
            continue
        cand.append((n, vals))
    if not cand:
        return gi, []
    lo = [min(c[1][k] for c in cand) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cand) for k in range(len(gi))]
    scored = []
    for n, vals in cand:
        norm = [(v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k, v in enumerate(vals)]
        d = math.sqrt(sum(x * x for x in norm) / len(norm))
        scored.append((d, n, vals))
    scored.sort()
    return gi, scored


def main():
    header, data = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    gi, scored = rank(header, data, subset)
    print("Plans closest to the ideal (lowest effort, months, defects, risk together):")
    print("row  score  " + "  ".join(header[i] for i in gi))
    for d, n, vals in scored[:5]:
        print(n, round(d, 4), *[round(v, 2) for v in vals])
    best = [n for _, n, _ in scored[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
