import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, rows, subset=None):
    gi = goal_indices(header)
    cand = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) < len(header):
            continue
        vals = [to_num(r[i]) for i in gi]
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
        d = (sum(x * x for x in norm) / len(norm)) ** 0.5
        scored.append((d, n, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return gi, scored


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a) for a in sys.argv[2:])
        except ValueError:
            subset = None
    header, rows = load(path)
    gi, scored = rank(header, rows, subset)
    print("Plans closest to the ideal (all four goals minimised, normalised distance; lower is better):")
    print("row\tscore\t" + "\t".join(header[i] for i in gi))
    for d, n, vals in scored[:5]:
        print(f"{n}\t{d:.4f}\t" + "\t".join(f"{v:g}" for v in vals))
    best = [n for _, n, _ in scored[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
