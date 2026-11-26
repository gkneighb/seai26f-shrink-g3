import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def goal_indices(header):
    return [i for i, h in enumerate(header) if h and h[-1] == "-" and not h.endswith("X")]


def to_num(s):
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    gi = goal_indices(header)
    vals = {}
    for r in candidates:
        row = data[r]
        v = []
        for i in gi:
            x = to_num(row[i]) if i < len(row) else None
            if x is None:
                v = None
                break
            v.append(x)
        if v is not None:
            vals[r] = v
    if not vals:
        return [], gi
    lo = [min(v[k] for v in vals.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(gi))]
    scored = []
    for r, v in vals.items():
        n = []
        for k, x in enumerate(v):
            span = hi[k] - lo[k]
            n.append((x - lo[k]) / span if span > 0 else 0.0)
        d = (sum(t * t for t in n) / len(n)) ** 0.5
        scored.append((d, r))
    scored.sort()
    return scored, gi


def main():
    header, data = load(sys.argv[1])
    if len(sys.argv) > 2:
        cands = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        cands = [c for c in cands if 0 <= c < len(data)]
    else:
        cands = list(range(len(data)))
    scored, gi = score_rows(header, data, cands)
    top = scored[:5]
    print("Best plans (closest to ideal on all of effort, months, defects, risk; lower distance is better):")
    for d, r in top:
        goals = ", ".join(f"{header[i]}={data[r][i]}" for i in gi)
        print(f"row {r}: distance={d:.4f}; {goals}")
    print("RESULT " + json.dumps({"best": [r for _, r in top]}))


if __name__ == "__main__":
    main()
