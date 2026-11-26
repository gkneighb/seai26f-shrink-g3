import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return [h.strip() for h in header], rows


def main(argv):
    path = argv[1]
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)

    subset = None
    if len(argv) > 2:
        subset = set()
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass

    vals = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        s = r[gi].strip()
        if s == "?" or s == "":
            continue
        try:
            v = float(s)
        except ValueError:
            continue
        vals.append((v, i))

    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return

    vals.sort()
    costs = [v for v, _ in vals]
    med = statistics.median(costs)
    mad = statistics.median([abs(c - med) for c in costs]) or 1e-12
    print(f"{len(vals)} configs considered; median bill {med:.6g}, "
          f"min {costs[0]:.6g}, max {costs[-1]:.6g}")
    print("Cheapest configs (lower bill is better):")
    best = vals[:5]
    for v, i in best:
        z = (v - med) / (1.4826 * mad)
        params = ", ".join(f"{h}={rows[i][j]}" for j, h in enumerate(header)
                           if j != gi and j < len(rows[i]))
        print(f"row {i}: bill {v:.6g} (robust z {z:.2f}) | {params}")
    print("RESULT " + json.dumps({"best": [i for _, i in best]}))


if __name__ == "__main__":
    main(sys.argv)
