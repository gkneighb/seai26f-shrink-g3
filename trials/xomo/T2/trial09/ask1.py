import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def goal_indexes(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def score_rows(header, rows, allowed=None):
    gi = goal_indexes(header)
    data = {}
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
            data[n] = vals
        except (ValueError, IndexError):
            continue
    if not data:
        return [], gi, data
    lo = [min(v[k] for v in data.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in data.values()) for k in range(len(gi))]
    scored = []
    for n, v in data.items():
        norm = [(v[k] - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k in range(len(gi))]
        d = (sum(x * x for x in norm) / len(norm)) ** 0.5
        scored.append((d, n))
    scored.sort()
    return scored, gi, data


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        try:
            allowed = set(int(a) for a in sys.argv[2:])
        except ValueError:
            allowed = None
    header, rows = load(path)
    scored, gi, data = score_rows(header, rows, allowed)
    print("Plans ranked by closeness to the ideal (minimum) on all of:",
          ", ".join(header[i] for i in gi))
    print("Score = normalised root-mean-square distance to ideal (0 is best).")
    best = [n for _, n in scored[:5]]
    for d, n in scored[:5]:
        vals = ", ".join("%s=%g" % (header[i], v) for i, v in zip(gi, data[n]))
        print("row %d: score %.3f; %s" % (n, d, vals))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
