import sys
import csv
import json
import math


def is_missing(v):
    return v is None or v.strip() == "?" or v.strip() == ""


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def build_features(header, data, feat_idx):
    # numeric if parseable, else categorical codes
    cols = []
    for j in feat_idx:
        vals = [r[j].strip() if j < len(r) else "?" for r in data]
        nums = [to_float(v) if not is_missing(v) else None for v in vals]
        known = [v for v, x in zip(vals, nums) if not is_missing(v)]
        if all(x is not None for x, v in zip(nums, vals) if not is_missing(v)):
            known_nums = [x for x in nums if x is not None]
            m = sum(known_nums) / len(known_nums) if known_nums else 0.0
            cols.append([x if x is not None else m for x in nums])
        else:
            cats = sorted(set(known))
            code = {c: i for i, c in enumerate(cats)}
            cols.append([float(code[v]) if v in code else (len(cats) - 1) / 2.0 for v in vals])
    # standardize
    out = []
    for col in cols:
        m = sum(col) / len(col)
        sd = math.sqrt(sum((x - m) ** 2 for x in col) / len(col)) or 1.0
        out.append([(x - m) / sd for x in col])
    return [[out[c][i] for c in range(len(out))] for i in range(len(data))]


def predict(train_X, train_y, test_X, lam=1.0, k=5):
    n = len(train_y)
    if n == 0:
        return [0.0] * len(test_X)
    mean_y = sum(train_y) / n
    if n < 3:
        return [mean_y] * len(test_X)
    d = len(train_X[0])
    # ridge with bias
    size = d + 1
    A = [[0.0] * size for _ in range(size)]
    b = [0.0] * size
    for x, y in zip(train_X, train_y):
        xv = x + [1.0]
        for i in range(size):
            b[i] += xv[i] * y
            for j in range(size):
                A[i][j] += xv[i] * xv[j]
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    preds = []
    lo, hi = min(train_y), max(train_y)
    for t in test_X:
        lin = sum(wi * xi for wi, xi in zip(w, t + [1.0]))
        dists = sorted(
            (math.sqrt(sum((a - c) ** 2 for a, c in zip(t, x))), y)
            for x, y in zip(train_X, train_y)
        )[:k]
        ws = [1.0 / (dd + 1e-6) for dd, _ in dists]
        knn = sum(wi * y for wi, (_, y) in zip(ws, dists)) / sum(ws)
        p = 0.5 * lin + 0.5 * knn
        span = hi - lo
        p = min(max(p, lo - 0.1 * span), hi + 0.1 * span)
        preds.append(p)
    return preds


def main():
    path = sys.argv[1]
    header, data = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    explicit = None
    if len(sys.argv) > 2:
        try:
            explicit = {int(a) for a in sys.argv[2:]}
        except ValueError:
            explicit = None

    def goal_missing(r):
        return all(g >= len(r) or is_missing(r[g]) for g in goal_idx)

    if explicit is not None:
        targets = [i for i in sorted(explicit) if 0 <= i < len(data)]
    else:
        targets = [i for i, r in enumerate(data) if goal_missing(r)]
    tset = set(targets)

    X = build_features(header, data, feat_idx)
    guesses = {}
    for g in goal_idx:
        tr = [i for i, r in enumerate(data)
              if i not in tset and g < len(r) and not is_missing(r[g]) and to_float(r[g]) is not None]
        ytr = [to_float(data[i][g]) for i in tr]
        preds = predict([X[i] for i in tr], ytr, [X[i] for i in targets])
        for i, p in zip(targets, preds):
            guesses.setdefault(str(i), {})[header[g]] = round(p, 4)

    for i in targets:
        for name, v in guesses[str(i)].items():
            print(f"Row {i}: estimated {name} = {v}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
