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


def parse_goal(rows, idx):
    vals = {}
    for i, r in enumerate(rows):
        if idx < len(r):
            s = r[idx].strip()
            if s != "?" and s != "":
                try:
                    vals[i] = float(s)
                except ValueError:
                    pass
    return vals


def analyse(path, subset=None):
    header, rows = load(path)
    gname = "Aws-theano-"
    gi = header.index(gname) if gname in header else len(header) - 1
    vals = parse_goal(rows, gi)
    if subset:
        vals = {k: v for k, v in vals.items() if k in subset}
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    data = list(vals.values())
    med = statistics.median(data)
    mean = statistics.mean(data)
    sd = statistics.pstdev(data) or 1.0
    qs = statistics.quantiles(data, n=4) if len(data) >= 2 else [data[0]] * 3
    q1, q3 = qs[0], qs[2]
    iqr = q3 - q1
    fence = q1 - 1.5 * iqr
    order = sorted(vals, key=lambda k: (vals[k], k))
    best = order[:5]
    print(f"Rows considered: {len(data)}")
    print(f"Bill: min={min(data):.4g} median={med:.4g} mean={mean:.4g} max={max(data):.4g}")
    print(f"Q1={q1:.4g} Q3={q3:.4g} low outlier fence={fence:.4g}")
    n_out = sum(1 for v in data if v < fence)
    print(f"Rows below the outlier fence: {n_out}")
    print("Cheapest configs (best first):")
    for k in best:
        z = (vals[k] - mean) / sd
        cfg = ", ".join(f"{h}={rows[k][j]}" for j, h in enumerate(header) if j != gi)
        print(f"  row {k}: bill={vals[k]:.4g} (z={z:.2f}) {cfg}")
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
