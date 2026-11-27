import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def goal_indexes(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and h[:1].isupper()]


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, rows, subset=None):
    gi = goal_indexes(header)
    cands = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) < len(header):
            continue
        vals = [to_float(r[i]) for i in gi]
        if any(v is None for v in vals):
            continue
        cands.append((n, vals))
    if not cands:
        return gi, []
    lo = [min(c[1][k] for c in cands) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cands) for k in range(len(gi))]
    scored = []
    for n, vals in cands:
        norm = [(v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k, v in enumerate(vals)]
        d = (sum(x * x for x in norm) / len(norm)) ** 0.5
        scored.append((d, n, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return gi, scored


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    header, rows = load(path)
    gi, scored = rank(header, rows, subset)
    print("Best plans (distance to ideal over normalised EFFORT, MONTHS, DEFECTS, RISKS; lower is better):")
    top = scored[:5]
    for d, n, vals in top:
        goals = ", ".join(f"{header[i]}={v:g}" for i, v in zip(gi, vals))
        print(f"row {n}: score={d:.4f}  {goals}")
    best = [n for _, n, _ in top]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
