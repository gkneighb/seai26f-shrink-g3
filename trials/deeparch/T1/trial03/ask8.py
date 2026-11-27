import csv
import json
import sys
import itertools
from statistics import median


def parse(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def roles(header):
    inputs, goal = [], None
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            if goal is None:
                goal = i
        elif not h[0].isupper():
            inputs.append(i)
    return inputs, goal


def fit(rows, inputs, goal):
    data = []
    for r in rows:
        try:
            y = float(r[goal])
        except (ValueError, IndexError):
            continue
        data.append((r, y))
    mu = sum(y for _, y in data) / len(data)
    eff = {c: {} for c in inputs}
    lam = 1.0
    for _ in range(30):
        for c in inputs:
            sums, cnt = {}, {}
            for r, y in data:
                v = r[c]
                if v == "?":
                    continue
                pred = mu + sum(eff[k].get(r[k], 0.0) for k in inputs if k != c)
                sums[v] = sums.get(v, 0.0) + (y - pred)
                cnt[v] = cnt.get(v, 0) + 1
            eff[c] = {v: sums[v] / (cnt[v] + lam) for v in sums}
    return eff


def solve(header, rows, idx):
    inputs, goal = roles(header)
    ys = []
    for r in rows:
        try:
            ys.append(float(r[goal]))
        except ValueError:
            pass
    med = median(ys)
    row = rows[idx]
    cur = float(row[goal])
    name = header[goal]
    print(f"Row {idx}: {name} = {cur:g}; typical (median) = {med:g}")
    if cur <= med:
        print("This config is already at or under typical; no change needed.")
        return {}
    eff = fit(rows, inputs, goal)
    options = {}
    for c in inputs:
        cv = row[c]
        base = eff[c].get(cv, 0.0)
        options[c] = [(v, e - base) for v, e in eff[c].items() if v != cv]
    best = None
    for k in range(1, len(inputs) + 1):
        if k > 3:
            break
        for cols in itertools.combinations(inputs, k):
            for combo in itertools.product(*[options[c] for c in cols]):
                pred = cur + sum(d for _, d in combo)
                if pred < med and (best is None or pred < best[0]):
                    best = (pred, cols, [v for v, _ in combo])
        if best:
            break
    if best is None:
        # greedy fallback
        chosen, pred = {}, cur
        while pred >= med and len(chosen) < len(inputs):
            cand = None
            for c in inputs:
                if c in chosen:
                    continue
                for v, d in options[c]:
                    if cand is None or d < cand[2]:
                        cand = (c, v, d)
            if cand is None:
                break
            chosen[cand[0]] = cand[1]
            pred += cand[2]
        best = (pred, list(chosen), list(chosen.values()))
    pred, cols, vals = best
    changes = {header[c]: v for c, v in zip(cols, vals)}
    for c, v in zip(cols, vals):
        print(f"Change {header[c]}: {row[c]} -> {v}")
    print(f"Predicted {name}: about {pred:g} (typical {med:g}); "
          f"{len(changes)} knob(s) changed. Estimate from an additive model fit to the data.")
    return changes


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, rows = parse(sys.argv[1])
    idx = int(sys.argv[2])
    changes = solve(header, rows, idx)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
