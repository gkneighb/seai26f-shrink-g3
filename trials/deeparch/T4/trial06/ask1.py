import csv
import json
import statistics
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    cand = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if goal_idx >= len(r):
            continue
        v = to_float(r[goal_idx])
        if v is None:
            continue
        cand.append((v, i))
    cand.sort()
    vals = [v for v, _ in cand]
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals]) or 1e-12
    thr = med - 3 * 1.4826 * mad
    unusual = [(v, i) for v, i in cand if v < thr]
    print(f"Rows with a bill: {len(vals)}; median bill {med:.4g}; "
          f"min {vals[0]:.4g}; max {vals[-1]:.4g}")
    print(f"Unusually cheap (below median - 3 robust SD = {thr:.4g}): {len(unusual)} rows")
    print("Cheapest configs (lower is better):")
    for v, i in cand[:5]:
        cfg = ", ".join(f"{header[j]}={rows[i][j]}" for j in range(len(header))
                        if j != goal_idx and j not in ignore and j < len(rows[i]))
        print(f"  row {i}: bill={v:.4g} | {cfg}")
    best = [i for _, i in cand[:5]]
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
