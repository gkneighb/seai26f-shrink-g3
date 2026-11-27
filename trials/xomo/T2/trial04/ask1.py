import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def to_float(s):
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except (ValueError, TypeError):
        return None


def rank(header, rows, candidates):
    gi = goal_indices(header)
    vals = {}
    for r in candidates:
        if r >= len(rows):
            continue
        v = [to_float(rows[r][i]) if i < len(rows[r]) else None for i in gi]
        if all(x is not None for x in v):
            vals[r] = v
    if not vals:
        return gi, []
    lo = [min(v[k] for v in vals.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(gi))]
    scored = []
    for r, v in vals.items():
        d = 0.0
        for k, x in enumerate(v):
            span = hi[k] - lo[k]
            n = (x - lo[k]) / span if span > 0 else 0.0
            d += n * n
        scored.append((math.sqrt(d / len(gi)), r))
    scored.sort()
    return gi, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"best": []}')
        return
    header, rows = load(sys.argv[1])
    if len(sys.argv) > 2:
        cands = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit():
                    cands.append(int(p))
    else:
        cands = list(range(len(rows)))
    gi, scored = rank(header, rows, cands)
    print("Plans closest to the ideal (all goals minimised, normalised; 0 = best on everything):")
    print("row\tscore\t" + "\t".join(header[i] for i in gi))
    for s, r in scored[:5]:
        print(f"{r}\t{s:.4f}\t" + "\t".join(rows[r][i] for i in gi))
    best = [r for _, r in scored[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
