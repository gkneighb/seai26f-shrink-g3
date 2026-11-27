import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def goal_indices(header):
    idx = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") and h[0].isupper():
            idx.append(i)
    return idx


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(path, only=None):
    header, data = load(path)
    gi = goal_indices(header)
    cands = []
    for n, r in enumerate(data):
        if only is not None and n not in only:
            continue
        if len(r) < len(header):
            continue
        vals = [to_num(r[i]) for i in gi]
        if any(v is None for v in vals):
            continue
        cands.append((n, vals))
    if not cands:
        return header, gi, []
    lo = [min(c[1][k] for c in cands) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cands) for k in range(len(gi))]
    scored = []
    for n, vals in cands:
        norm = [(v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k, v in enumerate(vals)]
        d = math.sqrt(sum(x * x for x in norm) / len(norm))
        scored.append((d, n, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return header, gi, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = None
    if len(sys.argv) > 2:
        try:
            only = set(int(a) for a in sys.argv[2:])
        except ValueError:
            only = None
    header, gi, scored = analyse(sys.argv[1], only)
    names = [header[i] for i in gi]
    print("Plans ranked by closeness to the ideal (lowest effort, months, defects, risk together).")
    print("Score = normalised distance to the ideal point (0 is best, 1 is worst).")
    top = scored[:5]
    for d, n, vals in top:
        s = ", ".join("%s=%g" % (nm, v) for nm, v in zip(names, vals))
        print("row %d: score %.4f; %s" % (n, d, s))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in top]}))


if __name__ == "__main__":
    main()
