import csv
import json
import statistics
import sys
from itertools import combinations, product


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[c.strip() for c in r] for r in reader if r]
    return header, rows


def roles(header):
    goal = None
    inputs = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            if h.endswith("-") and goal is None:
                goal = i
            continue
        inputs.append(i)
    return goal, inputs


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def fit_additive(data, inputs, ys, lam=1.0, iters=30):
    mu = sum(ys) / len(ys)
    eff = {c: {} for c in inputs}
    for c in inputs:
        for r in data:
            eff[c][r[c]] = 0.0
    for _ in range(iters):
        for c in inputs:
            sums, cnt = {}, {}
            for r, y in zip(data, ys):
                p = mu + sum(eff[k][r[k]] for k in inputs if k != c)
                sums[r[c]] = sums.get(r[c], 0.0) + (y - p)
                cnt[r[c]] = cnt.get(r[c], 0) + 1
            for v in sums:
                eff[c][v] = sums[v] / (cnt[v] + lam)
    return mu, eff


def predict(mu, eff, inputs, row):
    return mu + sum(eff[c].get(row[c], 0.0) for c in inputs)


def solve(path, target_idx):
    header, rows = load(path)
    goal, inputs = roles(header)
    valid = [(r, num(r[goal])) for r in rows if len(r) > goal and num(r[goal]) is not None]
    ys_all = [y for _, y in valid]
    med = statistics.median(ys_all)
    row = rows[target_idx]
    cost = num(row[goal])
    print(f"Typical (median) {header[goal]}: {med:.6g}")
    print(f"Row {target_idx} {header[goal]}: {cost if cost is not None else 'missing'}")
    if cost is not None and cost < med:
        print("This config is already under the typical cost; no change needed.")
        return {}
    data = [r for r, _ in valid]
    ys = [y for _, y in valid]
    mu, eff = fit_additive(data, inputs, ys)
    base_pred = predict(mu, eff, inputs, row)

    for k in range(1, len(inputs) + 1):
        # observed rows differing in exactly k input columns
        best_obs = None
        for r, y in valid:
            diff = [c for c in inputs if r[c] != row[c]]
            if len(diff) == k and y < med:
                if best_obs is None or y < best_obs[0]:
                    best_obs = (y, diff, r)
        best_mod = None
        if k <= 3:
            vals = {c: [v for v in eff[c] if v != row[c]] for c in inputs}
            for cols in combinations(inputs, k):
                for vs in product(*[vals[c] for c in cols]):
                    cand = list(row)
                    for c, v in zip(cols, vs):
                        cand[c] = v
                    p = predict(mu, eff, inputs, cand)
                    if p < med and (best_mod is None or p < best_mod[0]):
                        best_mod = (p, cols, vs)
        if best_obs is not None:
            y, diff, r = best_obs
            changes = {header[c]: r[c] for c in diff}
            print(f"Smallest change found: {k} knob(s), confirmed by an observed run costing {y:.6g}.")
            for c in diff:
                print(f"  {header[c]}: {row[c]} -> {r[c]}")
            return changes
        if best_mod is not None:
            p, cols, vs = best_mod
            changes = {header[c]: v for c, v in zip(cols, vs)}
            print(f"Smallest change found: {k} knob(s), model-predicted cost about {p:.6g} (model estimate, not measured).")
            for c, v in zip(cols, vs):
                print(f"  {header[c]}: {row[c]} -> {v}")
            return changes
    print("No change found that gets under the typical cost.")
    return {}


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row]")
        return
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    changes = solve(sys.argv[1], idx)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
