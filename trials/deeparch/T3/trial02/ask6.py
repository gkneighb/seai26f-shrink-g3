import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def encode(cols, data):
    """Encode each feature column as floats (numeric if parseable, else category codes)."""
    enc = []
    for j in cols:
        vals = [r[j].strip() for r in data]
        present = [v for v in vals if v != "?" and v != ""]
        try:
            [float(v) for v in present]
            conv = lambda v: float(v)
        except ValueError:
            cats = {v: i for i, v in enumerate(sorted(set(present)))}
            conv = lambda v, c=cats: float(c[v])
        col = [np.nan if (v == "?" or v == "") else conv(v) for v in vals]
        arr = np.array(col, dtype=float)
        if np.isnan(arr).any():
            med = np.nanmedian(arr) if not np.all(np.isnan(arr)) else 0.0
            arr = np.where(np.isnan(arr), med, arr)
        enc.append(arr)
    return np.column_stack(enc)


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, data = load(path)
    header = [h.strip() for h in header]

    goal = [i for i, h in enumerate(header) if h.endswith("-")][0]
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]

    def gval(r):
        v = data[r][goal].strip()
        return None if v in ("?", "") else float(v)

    ga, gb = gval(a), gval(b)
    X = encode(feats, data)
    y = np.array([gval(i) if gval(i) is not None else np.nan for i in range(len(data))])
    known = ~np.isnan(y)

    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X[known], y[known])

    if ga is not None and gb is not None:
        better = "a" if ga <= gb else "b"
    else:
        pa, pb = model.predict(X[[a, b]])
        better = "a" if pa <= pb else "b"

    name = header[goal]
    print(f"Comparing row {a} (a) with row {b} (b) on {name} (training bill, lower is better).")
    print(f"Observed {name}: a = {data[a][goal]}, b = {data[b][goal]}")
    print(f"Launch config {better}: it has the lower bill.")

    base = X[a].copy()
    p0 = model.predict(base.reshape(1, -1))[0]
    scored = []
    for k, j in enumerate(feats):
        if data[a][j] == data[b][j]:
            continue
        mod = base.copy()
        mod[k] = X[b][k]
        delta = model.predict(mod.reshape(1, -1))[0] - p0
        support = delta if better == "a" else -delta
        scored.append((support, j))
    scored.sort(key=lambda t: -t[0])
    chosen = [s for s in scored if s[0] > 0][:3] or scored[:3]

    print("Settings that differ and, per a model fitted on the other runs, push the bill toward the chosen config:")
    reasons = []
    for support, j in chosen:
        print(f"  {header[j]}: a = {data[a][j]}, b = {data[b][j]} (estimated bill effect {support:+.4g})")
        reasons.append({"column": header[j], "a": data[a][j], "b": data[b][j]})

    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
