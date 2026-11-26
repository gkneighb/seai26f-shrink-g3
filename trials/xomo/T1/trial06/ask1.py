import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, allowed=None):
    gi = goal_indices(header)
    cand = []
    for n, r in enumerate(data):
        if allowed is not None and n not in allowed:
            continue
        vals = [to_num(r[i]) if i < len(r) else None for i in gi]
        if any(v is None for v in vals):
            continue
        cand.append((n, vals))
    if not cand:
        return gi, []
    lo = [min(c[1][k] for c in cand) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cand) for k in range(len(gi))]
    out = []
    for n, vals in cand:
        norm = []
        for k, v in enumerate(vals):
            span = hi[k] - lo[k]
            norm.append((v - lo[k]) / span if span > 0 else 0.0)
        d = math.sqrt(sum(x * x for x in norm) / len(norm))
        out.append((d, n, vals))
    out.sort(key=lambda t: (t[0], t[1]))
    return gi, out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    allowed = None
    if len(sys.argv) > 2:
        allowed = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    allowed.add(int(p))
                except ValueError:
                    pass
    gi, ranked = score_rows(header, data, allowed)
    print("Plans ranked by closeness to the ideal (zero effort, months, defects, risk),")
    print("using min-max normalised goals; lower distance is better.")
    print("Goals:", ", ".join(header[i] for i in gi))
    top = ranked[:5]
    for d, n, vals in top:
        print("row %d distance %.4f " % (n, d)
              + " ".join("%s=%g" % (header[i], v) for i, v in zip(gi, vals)))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in top]}))


if __name__ == "__main__":
    main()
