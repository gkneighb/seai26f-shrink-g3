import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def feature_cols(header):
    cols = []
    for i, h in enumerate(header):
        if not h:
            continue
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        if h[0].isupper():
            cols.append(i)
    return cols


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def build_matrix(header, rows):
    cols = feature_cols(header)
    data = []
    for c in cols:
        col = []
        for r in rows:
            try:
                x = float(r[c])
                if math.isnan(x):
                    x = None
            except (ValueError, IndexError):
                x = None
            col.append(x)
        data.append(col)
    mat = []
    for col in data:
        vals = [x for x in col if x is not None]
        med = median(vals)
        col = [med if x is None else x for x in col]
        col = [math.copysign(math.log1p(abs(x)), x) for x in col]
        m = median(col)
        mad = median([abs(x - m) for x in col]) * 1.4826
        if mad < 1e-9:
            mean = sum(col) / len(col)
            sd = math.sqrt(sum((x - mean) ** 2 for x in col) / len(col))
            mad = sd
        if mad < 1e-9:
            continue
        mat.append([max(-10.0, min(10.0, (x - m) / mad)) for x in col])
    n = len(rows)
    return [[mat[j][i] for j in range(len(mat))] for i in range(n)]


def scores(X, k=5):
    n = len(X)
    if n == 0:
        return []
    if n <= 2500:
        k = min(k, n - 1)
        out = []
        for i in range(n):
            xi = X[i]
            ds = []
            for j in range(n):
                if i != j:
                    ds.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(xi, X[j]))))
            ds.sort()
            out.append(sum(ds[:k]) / k if k > 0 else 0.0)
        return out
    return [sum(a * a for a in x) for x in X]


def main():
    header, rows = load(sys.argv[1])
    X = build_matrix(header, rows)
    sc = scores(X)
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    top = order[:5]
    print("Strangest methods (by distance to nearest neighbours in robust-scaled, log-transformed metrics):")
    for i in top:
        print("row %d score %.3f" % (i, sc[i]))
    print("Rows with unusually large metrics (size, complexity, many attributes) are candidates for generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
