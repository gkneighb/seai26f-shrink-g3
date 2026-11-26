import sys
import csv
import json
import numpy as np


def load(path):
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
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    X_all = []
    Y_all = []
    for r in rows:
        X_all.append([to_float(r[i]) for i in feat_idx])
        Y_all.append([to_float(r[i]) for i in goal_idx])

    train = [k for k, y in enumerate(Y_all) if all(v is not None for v in y)]
    test = [k for k, y in enumerate(Y_all) if all(v is None for v in y)]

    X = np.array([[np.nan if v is None else v for v in x] for x in X_all], dtype=float)
    col_med = np.nanmedian(X[train], axis=0) if train else np.zeros(X.shape[1])
    col_med = np.where(np.isnan(col_med), 0, col_med)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_med, inds[1])

    guesses = {}
    if train and test:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_predict

        Y = np.array([Y_all[k] for k in train], dtype=float)
        Xt = X[train]
        for j, gi in enumerate(goal_idx):
            model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
            if len(train) >= 10:
                pred = cross_val_predict(model, Xt, Y[:, j], cv=5)
                mae = float(np.mean(np.abs(pred - Y[:, j])))
                print(f"Cross-validated mean abs error for {header[gi]}: {mae:.4f}")
            model.fit(Xt, Y[:, j])
            p = model.predict(X[test])
            for k, v in zip(test, p):
                guesses.setdefault(str(k), {})[header[gi]] = float(v)
        for k in test:
            for gi in goal_idx:
                print(f"Row {k}: estimated {header[gi]} = {guesses[str(k)][header[gi]]:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
