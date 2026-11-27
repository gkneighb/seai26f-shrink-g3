import csv
import sys
import json
import statistics
from itertools import combinations, product


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_val(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def fit_additive(X, y, ncols, lam=2.0, iters=30):
    mu = sum(y) / len(y)
    eff = [dict() for _ in range(ncols)]
    for c in range(ncols):
        for x in X:
            eff[c][x[c]] = 0.0
    for _ in range(iters):
        for c in range(ncols):
            sums, cnts = {}, {}
            for x, t in zip(X, y):
                p = mu + sum(eff[j][x[j]] for j in range(ncols)) - eff[c][x[c]]
                sums[x[c]] = sums.get(x[c], 0.0) + (t - p)
                cnts[x[c]] = cnts.get(x[c], 0) + 1
            for v in sums:
                eff[c][v] = sums[v] / (cnts[v] + lam)
    return mu, eff


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2])
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    in_cols = [i for i in range(len(header)) if i != gi]
    names = [header[i] for i in in_cols]

    data = []
    for n, r in enumerate(rows):
        if r[gi].strip() in ("", "?"):
            continue
        try:
            g = float(r[gi])
        except ValueError:
            continue
        data.append((n, tuple(r[i].strip() for i in in_cols), g))

    med = statistics.median(g for _, _, g in data)
    row = rows[idx]
    cur = float(row[gi])
    cur_x = tuple(row[i].strip() for i in in_cols)
    print(f"Row {idx}: cost {cur:.6g}; typical (median) cost {med:.6g}")
    if cur <= med:
        print("This config is already at or under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    X = [x for _, x, _ in data]
    y = [g for _, _, g in data]
    nc = len(in_cols)
    mu, eff = fit_additive(X, y, nc)
    sd = statistics.pstdev(y) if len(y) > 1 else 0.0
    margin = 0.1 * sd

    def pred(x):
        return mu + sum(eff[c].get(x[c], 0.0) for c in range(nc))

    base = pred(cur_x)
    vals = [sorted(eff[c].keys()) for c in range(nc)]

    # model-based search
    model_best = None
    for k in range(1, 4):
        best = None
        for cols in combinations(range(nc), k):
            deltas_opts = []
            for c in cols:
                deltas_opts.append([(c, v) for v in vals[c] if v != cur_x[c]])
            for combo in product(*deltas_opts):
                p = base + sum(eff[c][v] - eff[c].get(cur_x[c], 0.0) for c, v in combo)
                if p < med - margin and (best is None or p < best[0]):
                    best = (p, combo)
        if best:
            model_best = (k, best)
            break

    # empirical: existing rows under median closest to this config
    emp_best = None
    for n, x, g in data:
        if g < med:
            d = sum(1 for a, b in zip(x, cur_x) if a != b)
            if emp_best is None or (d, g) < (emp_best[0], emp_best[1]):
                emp_best = (d, g, x)

    changes = {}
    if model_best and (emp_best is None or model_best[0] < emp_best[0]):
        k, (p, combo) = model_best
        for c, v in combo:
            changes[names[c]] = to_val(v)
        print(f"Model-predicted cost after change: {p:.6g} ({k} knob(s) changed)")
    elif emp_best:
        d, g, x = emp_best
        for c in range(nc):
            if x[c] != cur_x[c]:
                changes[names[c]] = to_val(x[c])
        print(f"Matches an observed run with cost {g:.6g} ({d} knob(s) changed)")
    else:
        print("No under-typical configuration found.")

    for k, v in changes.items():
        print(f"  set {k} = {v} (was {to_val(cur_x[names.index(k)])})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
