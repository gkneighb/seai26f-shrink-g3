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


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build_matrix(rows, idxs):
    cols = []
    for j in idxs:
        vals = [r[j].strip() for r in rows]
        nums = [to_float(v) if v != "?" else None for v in vals]
        if all(n is not None for v, n in zip(vals, nums) if v != "?"):
            col = np.array([np.nan if n is None else n for n in nums], dtype=float)
        else:
            cats = {}
            col = np.array([np.nan if v == "?" else cats.setdefault(v, len(cats)) for v in vals], dtype=float)
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        col = np.where(np.isnan(col), med, col)
        cols.append(col)
    return np.column_stack(cols)


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header) if i != goal and not h.endswith("X")]
    X = build_matrix(rows, feats)
    y_raw = [to_float(r[goal]) if r[goal].strip() != "?" else None for r in rows]
    ok = np.array([v is not None for v in y_raw])
    y = np.array([v if v is not None else np.nan for v in y_raw])

    ya, yb = y_raw[a], y_raw[b]
    if ya is None and yb is None:
        better = "a"
    elif ya is None:
        better = "b"
    elif yb is None:
        better = "a"
    else:
        better = "b" if yb < ya else "a"

    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    model.fit(X[ok], y[ok])
    xa, xb = X[a].copy(), X[b].copy()
    base = model.predict([xa])[0]
    effects = []
    for k, j in enumerate(feats):
        if xa[k] == xb[k]:
            continue
        t = xa.copy()
        t[k] = xb[k]
        eff = model.predict([t])[0] - base  # change in cost moving a -> b's value
        effects.append((eff, header[j], rows[a][j], rows[b][j]))

    # Aligned: if b better, moving to b's value lowers cost (eff<0); else eff>0
    sgn = -1 if better == "b" else 1
    aligned = sorted([e for e in effects if sgn * e[0] > 0], key=lambda e: -abs(e[0]))
    chosen = aligned[:3]
    if not chosen:
        chosen = sorted(effects, key=lambda e: -abs(e[0]))[:3]

    win, lose = (b, a) if better == "b" else (a, b)
    print(f"Row {a}: bill {rows[a][goal]}   Row {b}: bill {rows[b][goal]}")
    print(f"Launch row {win} rather than row {lose}: it has the lower training bill "
          f"({rows[win][goal]} vs {rows[lose][goal]}).")
    print("Settings that, according to a model fitted on all runs, most explain the gap:")
    for eff, name, va, vb in chosen:
        print(f"  {name}: row {a} = {va}, row {b} = {vb} (model-estimated bill change "
              f"switching row {a} to row {b} value: {eff:+.4g})")
    print("Note: this is a model-based attribution, not a controlled experiment.")

    reasons = [{"column": name, "a": va, "b": vb} for _, name, va, vb in chosen]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
