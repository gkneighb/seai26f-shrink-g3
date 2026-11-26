import sys
import csv
import math
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def goal_cols(header):
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, rows, subset=None):
    gi = goal_cols(header)
    idx = range(len(rows)) if subset is None else subset
    cand = {}
    for r in idx:
        if r < 0 or r >= len(rows):
            continue
        vals = []
        for i in gi:
            v = to_num(rows[r][i]) if i < len(rows[r]) else None
            vals.append(v)
        if any(v is None for v in vals):
            continue
        cand[r] = vals
    if not cand:
        return []
    lo = [min(v[k] for v in cand.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in cand.values()) for k in range(len(gi))]
    out = []
    for r, vals in cand.items():
        tot = 0.0
        for k, i in enumerate(gi):
            span = hi[k] - lo[k]
            n = (vals[k] - lo[k]) / span if span > 0 else 0.0
            if header[i].endswith("+"):
                n = 1 - n
            tot += n * n
        out.append((math.sqrt(tot / len(gi)), r, vals))
    out.sort(key=lambda t: (t[0], t[1]))
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.append(int(p))
                except ValueError:
                    pass
    ranked = score_rows(header, rows, subset)
    gi = goal_cols(header)
    print("Best plans (distance to ideal over normalized effort, months, defects, risk; lower is better):")
    for d, r, vals in ranked[:5]:
        goals = ", ".join("%s=%g" % (header[i], v) for i, v in zip(gi, vals))
        print("row %d: score %.4f  %s" % (r, d, goals))
    best = [r for _, r, _ in ranked[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
