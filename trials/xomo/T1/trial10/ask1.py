import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyze(path, subset=None):
    header, data = load(path)
    goals = [i for i, h in enumerate(header)
             if h.endswith("-") and not h.endswith("X")]
    goal_names = [header[i] for i in goals]
    idxs = list(range(len(data)))
    if subset:
        idxs = [i for i in subset if 0 <= i < len(data)]
    vals = {}
    for i in idxs:
        r = data[i]
        v = [to_num(r[g]) if g < len(r) else None for g in goals]
        if all(x is not None for x in v):
            vals[i] = v
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    lo = [min(v[k] for v in vals.values()) for k in range(len(goals))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(goals))]

    def score(v):
        s = 0.0
        for k, x in enumerate(v):
            rng = hi[k] - lo[k]
            n = (x - lo[k]) / rng if rng > 0 else 0.0
            s += n * n
        return (s / len(v)) ** 0.5

    ranked = sorted(vals, key=lambda i: (score(vals[i]), i))
    best = ranked[:5]
    print("Goals (all minimised): " + ", ".join(goal_names))
    print("Rows considered: %d" % len(vals))
    print("Best plans by distance to ideal (0 = best on all goals, 1 = worst):")
    for i in best:
        print("row %d score %.4f  " % (i, score(vals[i])) +
              ", ".join("%s=%g" % (n, x) for n, x in zip(goal_names, vals[i])))
    print("Goal ranges seen: " + "; ".join(
        "%s %g..%g" % (n, lo[k], hi[k]) for k, n in enumerate(goal_names)))
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.append(int(p))
                except ValueError:
                    pass
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
