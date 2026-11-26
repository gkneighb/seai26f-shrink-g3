import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

TARGET = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def level_order(vals):
    uniq = sorted(set(vals), key=lambda v: (tofloat(v) is None, tofloat(v) if tofloat(v) is not None else 0, v))
    return uniq


def jsonval(s):
    f = tofloat(s)
    if f is None:
        return s
    return int(f) if f == int(f) and "." not in s and "e" not in s.lower() else f


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    ti = header.index(TARGET)
    inputs = [i for i, h in enumerate(header) if i != ti and not h.endswith("X")]
    names = [header[i] for i in inputs]
    X = [[r[i].strip() for i in inputs] for r in rows]
    y = [tofloat(r[ti].strip()) if r[ti].strip() != "?" else None for r in rows]
    ok = [k for k, v in enumerate(y) if v is not None]
    yt = np.array([y[k] for k in ok])
    median = float(np.median(yt))

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(X)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1, min_samples_leaf=1)
    model.fit(enc.transform([X[k] for k in ok]), yt)

    row = X[idx]
    base_pred = float(model.predict(enc.transform([row]))[0])
    cur = y[idx] if y[idx] is not None else base_pred
    print(f"Row {idx}: current {TARGET} = {cur:.4g} (model estimate {base_pred:.4g})")
    print(f"Typical (median) {TARGET} = {median:.4g}")
    if cur < median and base_pred < median:
        print("This config is already under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    levels = []
    for j in range(len(inputs)):
        levels.append(level_order([x[j] for x in X]))
    pos = [{v: p for p, v in enumerate(l)} for l in levels]

    def dist(j, v):
        n = len(levels[j])
        return abs(pos[j][v] - pos[j][row[j]]) / max(n - 1, 1)

    margin = 0.0
    best = None
    for k in range(1, 4):
        cands = []
        combos = []
        for cols in itertools.combinations(range(len(inputs)), k):
            opts = [[v for v in levels[j] if v != row[j]] for j in cols]
            for vals in itertools.product(*opts):
                new = list(row)
                for j, v in zip(cols, vals):
                    new[j] = v
                combos.append((cols, vals, new))
        if not combos:
            continue
        preds = model.predict(enc.transform([c[2] for c in combos]))
        for (cols, vals, _), p in zip(combos, preds):
            if p < median - margin:
                d = sum(dist(j, v) for j, v in zip(cols, vals))
                cands.append((d, p, cols, vals))
        if cands:
            cands.sort(key=lambda t: (t[0], t[1]))
            best = cands[0]
            break

    if best is None:
        print("No small change found that brings the predicted cost under the typical run.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    d, p, cols, vals = best
    changes = {}
    for j, v in zip(cols, vals):
        changes[names[j]] = jsonval(v)
        print(f"Change {names[j]}: {row[j]} -> {v}")
    print(f"Predicted {TARGET} after change: {p:.4g} (typical {median:.4g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
