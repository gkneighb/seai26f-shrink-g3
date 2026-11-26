import sys
import csv
import json
import math
import statistics


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            M[i][i] = 1e-12
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                for c in range(i, n + 1):
                    M[r][c] -= f * M[i][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def fmt(v, is_int):
    if is_int:
        return int(round(v))
    return float(round(v, 6))


def main():
    path = sys.argv[1]
    ridx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goal = len(header) - 1
    inputs = list(range(goal))
    data = [[num(c) for c in r[:len(header)]] for r in rows]
    costs = [r[goal] for r in data if r[goal] is not None]
    med = statistics.median(costs)
    cur = data[ridx]
    cost = cur[goal]
    print(f"Row {ridx}: {header[goal]} = {cost}; typical (median) = {med}")
    if cost is None or cost <= med:
        print("This config is not above the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    # column stats
    colvals = {j: [r[j] for r in data if r[j] is not None] for j in inputs}
    mean = {j: statistics.mean(colvals[j]) for j in inputs}
    sd = {j: (statistics.pstdev(colvals[j]) or 1.0) for j in inputs}
    lo = {j: min(colvals[j]) for j in inputs}
    hi = {j: max(colvals[j]) for j in inputs}
    rng = {j: (hi[j] - lo[j]) or 1.0 for j in inputs}
    isint = {j: all(abs(v - round(v)) < 1e-9 for v in colvals[j]) for j in inputs}

    train = [r for r in data if r[goal] is not None and all(r[j] is not None for j in inputs)]
    n = len(inputs)
    X = [[(r[j] - mean[j]) / sd[j] for j in inputs] for r in train]
    y = [r[goal] for r in train]
    ym = statistics.mean(y)
    lam = 1.0
    A = [[sum(x[a] * x[b] for x in X) + (lam if a == b else 0.0) for b in range(n)] for a in range(n)]
    bv = [sum(x[a] * (yy - ym) for x, yy in zip(X, y)) for a in range(n)]
    wstd = solve(A, bv)
    w = {j: wstd[k] / sd[j] for k, j in enumerate(inputs)}  # per raw unit
    resid = [yy - (ym + sum(wstd[k] * x[k] for k in range(n))) for x, yy in zip(X, y)]
    rsd = statistics.pstdev(resid) if resid else 0.0

    start = {j: (cur[j] if cur[j] is not None else mean[j]) for j in inputs}
    target = med - 0.25 * rsd
    need = cost - target  # reduction required

    # greedy: biggest gain per normalized range first
    order = sorted(inputs, key=lambda j: -abs(w[j]) * rng[j])
    new = dict(start)
    remaining = need
    for j in order:
        if remaining <= 0:
            break
        if abs(w[j]) < 1e-12:
            continue
        direction = -1 if w[j] > 0 else 1
        bound = lo[j] if direction < 0 else hi[j]
        max_gain = abs(w[j]) * abs(bound - start[j])
        if max_gain <= 0:
            continue
        if max_gain >= remaining:
            delta = remaining / abs(w[j])
            v = start[j] + direction * delta
            if isint[j]:
                v = math.ceil(v) if direction > 0 else math.floor(v)
            v = min(max(v, lo[j]), hi[j])
            new[j] = v
            remaining = 0
        else:
            new[j] = bound
            remaining -= max_gain

    changes = {}
    for j in inputs:
        if abs(new[j] - start[j]) > 1e-12:
            changes[header[j]] = fmt(new[j], isint[j])
    pred = cost + sum(w[j] * (new[j] - start[j]) for j in inputs)
    print(f"Surrogate (ridge) model residual sd: {rsd:.4g}")
    if not changes:
        print("No knob change found that helps.")
    else:
        print("Recommended smallest knob change:")
        for j in inputs:
            h = header[j]
            if h in changes:
                print(f"  {h}: {cur[j]} -> {changes[h]}")
        print(f"Predicted {header[goal]} after change: {pred:.4g} (typical {med:.4g})")
        if remaining > 0:
            print("Warning: model suggests even the full range may not get under typical.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
