import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def analyse(header, rows):
    gi = header.index("Aws-theano-")
    data = []
    for i, row in enumerate(rows):
        try:
            y = float(row[gi])
        except (ValueError, IndexError):
            continue
        if math.isnan(y):
            continue
        data.append((i, row, y))
    ys = sorted(d[2] for d in data)
    n = len(ys)
    if n == 0:
        return []
    thr = ys[int(0.75 * (n - 1))]
    base = sum(1 for y in ys if y > thr) / n
    mean = sum(ys) / n
    sd = (sum((y - mean) ** 2 for y in ys) / n) ** 0.5 or 1.0
    print(f"{n} runs; bill mean {mean:.4g}, max {ys[-1]:.4g}; expensive = bill > {thr:.4g} (top quarter)")
    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        groups = {}
        for _, row, y in data:
            if ci >= len(row) or row[ci] == "?":
                continue
            groups.setdefault(row[ci], []).append(y)
        best = None
        for v, vs in groups.items():
            m = len(vs)
            if m < max(5, 0.03 * n):
                continue
            vm = sum(vs) / m
            frac = sum(1 for y in vs if y > thr) / m
            z = (vm - mean) / (sd / math.sqrt(m))
            if best is None or z > best[0]:
                best = (z, v, vm, frac, m)
        if best and best[0] > 2:
            cands.append((best[0], name, best))
    cands.sort(reverse=True, key=lambda c: c[0])
    out = []
    for z, name, (_, v, vm, frac, m) in cands[:6]:
        print(f"{name} = {v}: {m} runs, mean bill {vm:.4g} (overall {mean:.4g}), "
              f"{frac:.0%} of them expensive (base {base:.0%})")
        out.append({"column": name, "value": v})
    if not out:
        print("No single setting clearly drives cost.")
    return out


def main():
    header, rows = load(sys.argv[1])
    factors = analyse(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
