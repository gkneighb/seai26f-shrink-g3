import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    X_all = []
    for r in rows:
        X_all.append([to_float(r[i]) if to_float(r[i]) is not None else np.nan for i in feat_idx])
    X_all = np.array(X_all, dtype=float)
    col_med = np.nanmedian(X_all, axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    inds = np.where(np.isnan(X_all))
    X_all[inds] = np.take(col_med, inds[1])

    guesses = {}
    for gi in goal_idx:
        y = [to_float(r[gi]) for r in rows]
        train = [k for k, v in enumerate(y) if v is not None]
        test = [k for k, v in enumerate(y) if v is None]
        if not test:
            continue
        if train:
            model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
            model.fit(X_all[train], np.array([y[k] for k in train]))
            preds = model.predict(X_all[test])
        else:
            preds = [0.0] * len(test)
        for k, p in zip(test, preds):
            guesses.setdefault(str(k), {})[header[gi]] = float(p)

    print("Estimated training bill (%s) for the requested configs:" % header[goal_idx[0]])
    for k, v in guesses.items():
        for g, p in v.items():
            print("row %s: %.4f" % (k, p))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
