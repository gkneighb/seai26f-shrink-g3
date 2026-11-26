import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def score_rows(header, rows, allowed=None):
    gi = goal_indices(header)
    items = []
    for n, r in enumerate(rows):
        if allowed is not None and n not in allowed:
            continue
        try:
            vals = []
            for i in gi:
                v = r[i].strip()
                if v == "?" or v == "":
                    raise ValueError
                vals.append(float(v))
        except (ValueError, IndexError):
            continue
        items.append((n, vals))
    if not items:
        return [], gi
    k = len(gi)
    lo = [min(v[j] for _, v in items) for j in range(k)]
    hi = [max(v[j] for _, v in items) for j in range(k)]
    out = []
    for n, v in items:
        norm = [(v[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0 for j in range(k)]
        d = (sum(x * x for x in norm) / k) ** 0.5
        out.append((d, n, v))
    out.sort()
    return out, gi


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        allowed = set(int(x) for x in sys.argv[2:])
    header, rows = load(path)
    ranked, gi = score_rows(header, rows, allowed)
    print("Plans ranked by closeness to the ideal (lowest effort, months, defects, risk together).")
    print("Score 0 = best on all goals, 1 = worst on all goals (normalised).")
    print("Goals:", ", ".join(header[i] for i in gi))
    best = ranked[:5]
    for d, n, v in best:
        print("row %d score %.4f " % (n, d) + " ".join("%s=%g" % (header[i], x) for i, x in zip(gi, v)))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in best]}))


if __name__ == "__main__":
    main()
