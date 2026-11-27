import csv
import sys
import json
import statistics
import itertools


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i]
        if abs(d) < 1e-12:
            continue
        for j in range(i, n + 1):
            M[i][j] /= d
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i]
                for j in range(i, n + 1):
                    M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def fit(rows, inputs, gi, lam=1.0):
    # one-hot ridge regression on symbol columns
    index = {}
    for c in inputs:
        for r in rows:
            k = (c, r[c])
            if r[c] != "?" and k not in index:
                index[k] = len(index)
    n = len(index) + 1
    ys = [float(r[gi]) for r in rows]
    mean = sum(ys) / len(ys)
    A = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for r, y in zip(rows, ys):
        act = [n - 1] + [index[(c, r[c])] for c in inputs if (c, r[c]) in index]
        for i in act:
            b[i] += y - mean
            for j in act:
                A[i][j] += 1.0
    for i in range(n - 1):
        A[i][i] += lam
    w = solve(A, b)
    return index, w, mean


def main():
    path = sys.argv[1]
    header, rows = load(sys.argv[2:3] and path)
    target_idx = int(sys.argv[2])
    gi = len(header) - 1
    inputs = list(range(gi))
    allrows = rows
    valid = [r for r in rows if len(r) == len(header) and r[gi] != "?"]
    med = statistics.median(float(r[gi]) for r in valid)
    row = allrows[target_idx]
    cur = float(row[gi])
    print("Typical (median) %s: %.4f" % (header[gi], med))
    print("Row %d actual: %.4f" % (target_idx, cur))
    if cur <= med:
        print("This config is already at or under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    index, w, mean = fit(valid, inputs, gi)
    bias = w[-1] + mean

    def contrib(c, v):
        k = (c, v)
        return w[index[k]] if k in index else 0.0

    base = bias + sum(contrib(c, row[c]) for c in inputs)
    # model offset so base matches actual for this row (residual correction)
    resid = cur - base
    vals = {c: sorted({r[c] for r in valid if r[c] != "?"} - {row[c]}) for c in inputs}
    cur_c = {c: contrib(c, row[c]) for c in inputs}
    best = None
    for k in range(1, 5):
        cands = []
        for cols in itertools.combinations(inputs, k):
            for combo in itertools.product(*[vals[c] for c in cols]):
                pred = base + resid
                for c, v in zip(cols, combo):
                    pred += contrib(c, v) - cur_c[c]
                cands.append((pred, cols, combo))
        ok = [x for x in cands if x[0] < med]
        if ok:
            best = min(ok)
            break
        if best is None or (cands and min(cands) < best):
            best = min(cands) if cands else None
    changes = {}
    if best:
        pred, cols, combo = best
        for c, v in zip(cols, combo):
            changes[header[c]] = v
        print("Smallest change found (model-predicted cost %.4f, median %.4f):" % (pred, med))
        for c, v in zip(cols, combo):
            print("  %s: %s -> %s" % (header[c], row[c], v))
        if pred >= med:
            print("Warning: no change predicted to get under the median; best effort shown.")
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
