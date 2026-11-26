import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

TARGET = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def encode(header, rows, feats):
    X = np.full((len(rows), len(feats)), np.nan)
    for j, c in enumerate(feats):
        k = header.index(c)
        vals = [r[k].strip() for r in rows]
        nums = [to_float(v) if v != "?" else None for v in vals]
        if all(n is not None for v, n in zip(vals, nums) if v != "?"):
            for i, n in enumerate(nums):
                if n is not None:
                    X[i, j] = n
        else:
            cats = {}
            for i, v in enumerate(vals):
                if v == "?":
                    continue
                X[i, j] = cats.setdefault(v, len(cats))
        col = X[:, j]
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        X[np.isnan(col), j] = med
    return X


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    t = header.index(TARGET)
    feats = [c for i, c in enumerate(header) if i != t and not c.endswith("X")]
    X = encode(header, rows, feats)
    y = np.array([to_float(r[t]) if r[t].strip() != "?" else np.nan for r in rows], dtype=float)
    ok = ~np.isnan(y)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X[ok], y[ok])

    def bill(i):
        return y[i] if ok[i] else float(model.predict(X[i:i + 1])[0])

    ba, bb = bill(a), bill(b)
    win, lose = (a, b) if ba <= bb else (b, a)
    better = "a" if win == a else "b"

    base = float(model.predict(X[lose:lose + 1])[0])
    contrib = []
    for j, c in enumerate(feats):
        k = header.index(c)
        if rows[a][k] == rows[b][k]:
            continue
        x = X[lose].copy()
        x[j] = X[win, j]
        d = base - float(model.predict(x.reshape(1, -1))[0])
        contrib.append((d, c))
    contrib.sort(reverse=True)
    chosen = [c for d, c in contrib if d > 0][:3]
    if not chosen:
        chosen = [c for d, c in sorted(contrib, key=lambda p: -abs(p[0]))[:2]]

    print(f"Row {a} bill: {rows[a][t]}  |  Row {b} bill: {rows[b][t]}")
    print(f"Launch row {win} (option '{better}'): it has the lower predicted/actual training bill "
          f"({min(ba, bb):.4g} vs {max(ba, bb):.4g}).")
    print("Settings that differ and most explain the cost gap (per a model fit on all runs):")
    reasons = []
    for c in chosen:
        k = header.index(c)
        print(f"  {c}: row {a} = {rows[a][k]}, row {b} = {rows[b][k]}")
        reasons.append({"column": c, "a": rows[a][k], "b": rows[b][k]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
