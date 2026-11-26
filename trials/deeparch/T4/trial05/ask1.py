import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for tok in a.replace(",", " ").split():
                try:
                    subset.add(int(tok))
                except ValueError:
                    pass
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    items = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if len(r) <= gi:
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            items.append((float(v), i))
        except ValueError:
            continue
    if not items:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    vals = sorted(v for v, _ in items)
    med = statistics.median(vals)
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    q1, q3 = q[0], q[2]
    iqr = q3 - q1
    fence = q1 - 1.5 * iqr
    items.sort()
    n_out = sum(1 for v, _ in items if v < fence)
    print(f"{len(items)} configs with a bill; median {med:.4g}, Q1 {q1:.4g}, Q3 {q3:.4g}")
    print(f"Unusually cheap threshold (Q1 - 1.5*IQR) = {fence:.4g}; {n_out} rows below it")
    print("Cheapest 5 configs:")
    best = []
    for v, i in items[:5]:
        best.append(i)
        cfg = ", ".join(f"{h}={rows[i][k]}" for k, h in enumerate(header) if k != gi)
        print(f"row {i}: bill {v:.4g} ({med / v:.2f}x cheaper than median) | {cfg}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
