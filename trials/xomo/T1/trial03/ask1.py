import sys
import csv
import math
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def goal_indices(header):
    idx = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            idx.append(i)
    return idx


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, data, subset=None):
    gi = goal_indices(header)
    cands = range(len(data)) if subset is None else subset
    vals = {}
    for r in cands:
        if r < 0 or r >= len(data):
            continue
        row = data[r]
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            vals[r] = v
    if not vals:
        return gi, []
    los = []
    his = []
    for k in range(len(gi)):
        col = [v[k] for v in vals.values()]
        los.append(min(col))
        his.append(max(col))
    scored = []
    for r, v in vals.items():
        tot = 0.0
        for k, i in enumerate(gi):
            span = his[k] - los[k]
            n = (v[k] - los[k]) / span if span > 0 else 0.0
            if header[i].endswith("+"):
                n = 1 - n
            tot += n * n
        scored.append((math.sqrt(tot / len(gi)), r))
    scored.sort()
    return gi, scored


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
    gi, scored = rank(header, data, subset)
    top = scored[:5]
    print("Best plans: closest to the ideal point (all goals minimised, normalised 0-1)")
    print("row score " + " ".join(header[i] for i in gi))
    for s, r in top:
        print(r, round(s, 4), " ".join(data[r][i] for i in gi))
    print("RESULT " + json.dumps({"best": [r for _, r in top]}))


if __name__ == "__main__":
    main()
