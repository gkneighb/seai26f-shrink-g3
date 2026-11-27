import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def is_number_col(name):
    return name[:1].isupper()


def parse_header(header):
    cols = []
    for i, h in enumerate(header):
        ignore = h.endswith("X")
        goal = None
        if h.endswith("+"):
            goal = "max"
        elif h.endswith("-"):
            goal = "min"
        cols.append({"i": i, "name": h, "ignore": ignore, "goal": goal,
                     "num": is_number_col(h)})
    return cols


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


def build_matrix(rows, feats):
    X = np.zeros((len(rows), len(feats)))
    for j, c in enumerate(feats):
        vals = [row[c["i"]].strip() for row in rows]
        floats = [to_float(v) if v != "?" else None for v in vals]
        if c["num"] or all(f is not None for f in floats if True):
            med_src = [f for f in floats if f is not None]
            med = float(np.median(med_src)) if med_src else 0.0
            X[:, j] = [f if f is not None else med for f in floats]
        else:
            cats = {}
            for k, v in enumerate(vals):
                X[k, j] = cats.setdefault(v, len(cats))
    return X


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    header, rows = load(path)
    cols = parse_header(header)
    goal = [c for c in cols if c["goal"] and not c["ignore"]][0]
    feats = [c for c in cols if not c["goal"] and not c["ignore"]]
    gi = goal["i"]
    sign = 1.0 if goal["goal"] == "min" else -1.0  # lower score = better

    X = build_matrix(rows, feats)
    y = np.array([to_float(r[gi]) if r[gi].strip() != "?" else np.nan for r in rows])
    ok = ~np.isnan(y)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X[ok], (sign * y)[ok])

    xa, xb = X[a].copy(), X[b].copy()
    pa = model.predict(xa[None])[0]
    pb = model.predict(xb[None])[0]

    ya = y[a] if ok[a] else None
    yb = y[b] if ok[b] else None
    if ya is not None and yb is not None:
        better = "a" if sign * ya < sign * yb else "b"
    else:
        better = "a" if pa < pb else "b"

    # per-feature effect on score (lower = better), moving from a to b
    effects = []
    for j, c in enumerate(feats):
        va, vb = rows[a][c["i"]], rows[b][c["i"]]
        if va == vb:
            continue
        t1 = xa.copy(); t1[j] = xb[j]
        t2 = xb.copy(); t2[j] = xa[j]
        e = 0.5 * ((model.predict(t1[None])[0] - pa) + (pb - model.predict(t2[None])[0]))
        effects.append((e, c["name"], va, vb))

    # effect e<0 means b's value lowers score (favours b)
    favour = [t for t in effects if (t[0] < 0) == (better == "b") and t[0] != 0]
    favour.sort(key=lambda t: -abs(t[0]))
    top = favour[:3]
    if not top:
        top = sorted(effects, key=lambda t: -abs(t[0]))[:3]

    name = goal["name"]
    print(f"Comparison of row {a} (a) and row {b} (b) on {name} (lower is better).")
    print(f"Observed {name}: a = {rows[a][gi]}, b = {rows[b][gi]}")
    print(f"Model-estimated {name}: a = {sign*pa:.4g}, b = {sign*pb:.4g}")
    print(f"Launch config {better}: it has the lower expected training bill.")
    print("Settings that differ and most explain the gap (model-based swap estimate):")
    for e, n, va, vb in top:
        print(f"  {n}: a = {va}, b = {vb} (estimated effect on bill {abs(e):.4g} in favour of {better})")

    reasons = [{"column": n, "a": va, "b": vb} for e, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
