import sys
import csv
import json


def parse_table(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def build(header, rows):
    import numpy as np
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]
    cols = []
    for i in feat_idx:
        raw = [to_float(r[i]) if i < len(r) else None for r in rows]
        if any(isinstance(x, str) for x in raw):
            cats = sorted({x if isinstance(x, str) else str(x) for x in raw if x is not None})
            m = {c: k for k, c in enumerate(cats)}
            raw = [None if x is None else float(m[x if isinstance(x, str) else str(x)]) for x in raw]
        cols.append(raw)
    X = np.array([[np.nan if c[k] is None else c[k] for c in cols] for k in range(len(rows))], dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        mask = np.isnan(col)
        if mask.any():
            med = np.nanmedian(col) if (~mask).any() else 0.0
            col[mask] = med
    Y = []
    for r in rows:
        Y.append([to_float(r[i]) if i < len(r) else None for i in goal_idx])
    return X, Y, goal_idx


def main():
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    path = sys.argv[1]
    header, rows = parse_table(path)
    X, Y, goal_idx = build(header, rows)
    n = len(rows)
    requested = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    missing = [k for k in range(n) if all(not isinstance(v, float) for v in Y[k])]
    targets = requested if requested is not None else missing
    guesses = {}
    for gi, gcol in enumerate(goal_idx):
        name = header[gcol]
        train = [k for k in range(n) if isinstance(Y[k][gi], float)]
        if not train:
            continue
        y = np.array([Y[k][gi] for k in train])
        Xt = X[train]
        if len(targets) == 0:
            continue
        preds = []
        if len(train) >= 5:
            rf = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1)
            rf.fit(Xt, y)
            gb = GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8)
            gb.fit(Xt, y)
            p = 0.5 * rf.predict(X[targets]) + 0.5 * gb.predict(X[targets])
        else:
            p = np.full(len(targets), float(np.mean(y)))
        for k, v in zip(targets, p):
            guesses.setdefault(str(k), {})[name] = float(v)
    print("Estimated training bill (%s) for the requested configs:" % ", ".join(header[i] for i in goal_idx))
    for k, d in guesses.items():
        for name, v in d.items():
            print("row %s: %s ~ %.4f" % (k, name, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
