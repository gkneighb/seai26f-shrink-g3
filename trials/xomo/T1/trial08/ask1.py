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
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, rows, subset=None):
    gi = goal_indices(header)
    idx = range(len(rows)) if subset is None else [i for i in subset if 0 <= i < len(rows)]
    data = {}
    for i in idx:
        r = rows[i]
        vals = []
        for g in gi:
            v = to_num(r[g]) if g < len(r) else None
            vals.append(v)
        if all(v is not None for v in vals):
            data[i] = vals
    if not data:
        return gi, []
    lo = [min(v[k] for v in data.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in data.values()) for k in range(len(gi))]
    scored = []
    for i, vals in data.items():
        tot = 0.0
        for k, g in enumerate(gi):
            span = hi[k] - lo[k]
            n = (vals[k] - lo[k]) / span if span > 0 else 0.0
            if header[g].endswith("+"):
                n = 1 - n
            tot += n * n
        scored.append(((tot / len(gi)) ** 0.5, i, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return gi, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            try:
                subset.append(int(a))
            except ValueError:
                pass
    gi, scored = score_rows(header, rows, subset)
    top = scored[:5]
    print("Best plans: lowest normalized distance to the ideal (0 = best on all of effort, months, defects, risk)")
    print("row\tscore\t" + "\t".join(header[g] for g in gi))
    for s, i, vals in top:
        print(f"{i}\t{s:.4f}\t" + "\t".join(f"{v:g}" for v in vals))
    print("RESULT " + json.dumps({"best": [i for _, i, _ in top]}))


if __name__ == "__main__":
    main()
