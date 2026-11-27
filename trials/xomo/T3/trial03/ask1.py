import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def goal_cols(header):
    return [i for i, h in enumerate(header) if h.endswith("-")]


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def analyse(path, subset=None):
    header, rows = load(path)
    gi = goal_cols(header)
    items = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        try:
            vals = [float(r[i]) for i in gi]
        except (ValueError, IndexError):
            continue
        items.append((n, vals))
    if not items:
        return header, gi, [], {}
    k = len(gi)
    lo = [min(v[j] for _, v in items) for j in range(k)]
    hi = [max(v[j] for _, v in items) for j in range(k)]
    norm = {}
    for n, v in items:
        norm[n] = [(v[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0
                   for j in range(k)]
    front = set()
    for n, _ in items:
        if not any(dominates(norm[m], norm[n]) for m, _ in items if m != n):
            front.add(n)
    score = {n: (sum(x * x for x in norm[n]) / k) ** 0.5 for n, _ in items}
    # non-dominated first, then by distance to ideal (all goals minimised)
    order = sorted(norm, key=lambda n: (n not in front, score[n]))
    return header, gi, order, {"norm": norm, "front": front, "score": score,
                               "raw": dict(items)}


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                subset.add(int(t))
    header, gi, order, info = analyse(path, subset)
    best = order[:5]
    print("Goals (all minimised):", ", ".join(header[i] for i in gi))
    if order:
        print("Non-dominated plans: %d of %d" % (len(info["front"]), len(order)))
    print("Top 5 plans (non-dominated first, then closest to the ideal on all four goals):")
    for n in best:
        vals = ", ".join("%s=%g" % (header[i], v) for i, v in zip(gi, info["raw"][n]))
        print("  row %d: %s | distance to ideal %.3f%s" % (
            n, vals, info["score"][n], " | non-dominated" if n in info["front"] else ""))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
