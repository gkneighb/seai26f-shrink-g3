import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    return [h.strip() for h in rows[0]], [[c.strip() for c in r] for r in rows[1:]]


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, data, subset=None):
    goals = [i for i, h in enumerate(header) if h.endswith("-") and h[0].isupper()]
    idxs = range(len(data)) if subset is None else [i for i in subset if 0 <= i < len(data)]
    vals = {}
    for i in idxs:
        r = data[i]
        v = [to_num(r[g]) if g < len(r) else None for g in goals]
        if all(x is not None for x in v):
            vals[i] = v
    if not vals:
        return goals, [], {}
    lo = [min(v[k] for v in vals.values()) for k in range(len(goals))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(goals))]
    scores = {}
    for i, v in vals.items():
        n = [(v[k] - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0 for k in range(len(goals))]
        scores[i] = (sum(x * x for x in n) / len(n)) ** 0.5
    order = sorted(scores, key=lambda i: (scores[i], i))
    return goals, order, vals


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.append(int(p))
                except ValueError:
                    pass
    goals, order, vals = rank(header, data, subset)
    best = order[:5]
    print("Plans closest to the ideal (lowest effort, months, defects, risk, normalised together):")
    for i in best:
        desc = ", ".join("%s=%g" % (header[g], v) for g, v in zip(goals, vals[i]))
        print("row %d: %s" % (i, desc))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
