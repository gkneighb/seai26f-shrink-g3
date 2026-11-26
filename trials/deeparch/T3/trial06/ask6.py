import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def roles(header):
    goal = None
    ignore = set()
    for i, h in enumerate(header):
        if h.endswith("X"):
            ignore.add(i)
        elif h.endswith("-") or h.endswith("+"):
            if goal is None:
                goal = i
    return goal, ignore


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def encode(rows, cols):
    X = np.zeros((len(rows), len(cols)))
    for j, c in enumerate(cols):
        vals = [r[c] for r in rows]
        nums = [to_float(v) if v != "?" else None for v in vals]
        if all(n is not None for v, n in zip(vals, nums) if v != "?"):
            present = [n for n in nums if n is not None]
            fill = float(np.median(present)) if present else 0.0
            X[:, j] = [n if n is not None else fill for n in nums]
        else:
            cats = {}
            for v in vals:
                cats.setdefault(v, len(cats))
            X[:, j] = [cats[v] for v in vals]
    return X


def analyse(path, a, b):
    header, rows = load(path)
    goal, ignore = roles(header)
    gname = header[goal]
    maximise = gname.endswith("+")
    cols = [i for i in range(len(header)) if i != goal and i not in ignore]
    X = encode(rows, cols)
    y = np.array([to_float(r[goal]) if r[goal] != "?" else np.nan for r in rows])
    ok = ~np.isnan(y)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X[ok], y[ok])

    ya, yb = y[a], y[b]
    if np.isnan(ya) or np.isnan(yb):
        pa, pb = model.predict(X[[a, b]])
        ya = pa if np.isnan(ya) else ya
        yb = pb if np.isnan(yb) else yb
    sign = -1.0 if maximise else 1.0  # cost-like: lower better
    if sign * ya <= sign * yb:
        w, l = a, b
    else:
        w, l = b, a
    better = "a" if w == a else "b"

    base_w = model.predict(X[[w]])[0]
    base_l = model.predict(X[[l]])[0]
    effects = []
    for j, c in enumerate(cols):
        if rows[a][c] == rows[b][c]:
            continue
        xl = X[l].copy(); xl[j] = X[w][j]
        xw = X[w].copy(); xw[j] = X[l][j]
        pl, pw = model.predict(np.array([xl, xw]))
        # benefit (in cost units) of having the winner's value of this column
        eff = 0.5 * ((base_l - pl) + (pw - base_w)) * sign
        effects.append((eff, c))
    effects.sort(reverse=True)
    good = [e for e in effects if e[0] > 0]
    chosen = good[:3] if good else effects[:1]

    print(f"Goal: {gname} (lower is better)")
    print(f"Row a ({a}): {rows[a][goal]}   Row b ({b}): {rows[b][goal]}")
    print(f"Launch row {better}: its bill is lower ({rows[w][goal]} vs {rows[l][goal]}).")
    print("Main settings behind the difference (estimated from a model fit on all runs;")
    print("effect = predicted change in bill from swapping that setting alone):")
    reasons = []
    for eff, c in chosen:
        print(f"  {header[c]}: a={rows[a][c]}, b={rows[b][c]} (est. effect {eff:.4g})")
        reasons.append({"column": header[c], "a": rows[a][c], "b": rows[b][c]})
    print("Note: this is a statistical estimate from past runs, not a controlled test.")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    result = analyse(path, a, b)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
