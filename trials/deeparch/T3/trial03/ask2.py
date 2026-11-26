import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(v):
    v = v.strip()
    if v == "" or v == "?":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    feat_idx = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]

    X_all = []
    y_all = []
    for row in rows:
        X_all.append([tofloat(row[i]) if i < len(row) else None for i in feat_idx])
        y_all.append(tofloat(row[gi]) if gi < len(row) else None)

    X_all = np.array([[np.nan if v is None else v for v in r] for r in X_all], dtype=float)
    col_med = np.nanmedian(np.where(np.isnan(X_all), np.nan, X_all), axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    idx = np.where(np.isnan(X_all))
    X_all[idx] = np.take(col_med, idx[1])

    known = [i for i, y in enumerate(y_all) if y is not None]
    unknown = [i for i, y in enumerate(y_all) if y is None]

    guesses = {}
    if known:
        Xk = X_all[known]
        yk = np.array([y_all[i] for i in known])
        model = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1)
        model.fit(Xk, yk)
        if unknown:
            preds = model.predict(X_all[unknown])
            for i, p in zip(unknown, preds):
                guesses[str(i)] = {goal: float(p)}
    else:
        for i in unknown:
            guesses[str(i)] = {goal: 0.0}

    for k, v in guesses.items():
        print("Row %s: predicted bill (%s) = %.4f" % (k, goal, v[goal]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
