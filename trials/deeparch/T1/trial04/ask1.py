import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def parse_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v != v:
        return None
    return v


def analyse(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    goal_idx = header.index("Aws-theano-")
    cands = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if goal_idx >= len(r):
            continue
        v = parse_num(r[goal_idx])
        if v is None:
            continue
        cands.append((v, i))
    cands.sort()
    vals = [v for v, _ in cands]
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = statistics.median(vals)
    if len(vals) >= 4:
        q = statistics.quantiles(vals, n=4)
        q1, q3 = q[0], q[2]
    else:
        q1 = q3 = med
    fence = q1 - 1.5 * (q3 - q1)
    print(f"Rows with a bill: {len(vals)}; median bill {med:.6g}, "
          f"min {vals[0]:.6g}, max {vals[-1]:.6g}")
    print(f"Unusually cheap threshold (Q1 - 1.5*IQR): {fence:.6g}; "
          f"rows below it: {sum(1 for v in vals if v < fence)}")
    print("Cheapest 5 configs (lowest bill first):")
    best = []
    for v, i in cands[:5]:
        best.append(i)
        cfg = ", ".join(f"{h}={x}" for h, x in zip(header, rows[i]) if h != "Aws-theano-")
        print(f"  row {i}: bill {v:.6g} | {cfg}")
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    subset.add(int(t))
                except ValueError:
                    pass
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
