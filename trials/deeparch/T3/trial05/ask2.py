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
    try:
        return float(v)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    train_X, train_y, test_rows = [], {g: [] for g in goal_idx}, []
    train_rows = []
    for n, row in enumerate(rows):
        gv = [row[g].strip() for g in goal_idx]
        if all(v == "?" for v in gv):
            test_rows.append(n)
        elif all(tofloat(v) is not None for v in gv):
            train_rows.append(n)

    def feats(row):
        return [tofloat(row[i]) if tofloat(row[i]) is not None else float("nan") for i in feat_idx]

    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_score

    X = np.array([feats(rows[n]) for n in train_rows], dtype=float)
    Xt = np.array([feats(rows[n]) for n in test_rows], dtype=float)
    if len(X):
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0, med)
        X = np.where(np.isnan(X), med, X)
        if len(Xt):
            Xt = np.where(np.isnan(Xt), med, Xt)

    guesses = {}
    for n in test_rows:
        guesses[str(n)] = {}
    for g in goal_idx:
        name = header[g]
        y = np.array([float(rows[n][g]) for n in train_rows])
        if len(y) == 0:
            preds = [0.0] * len(test_rows)
        else:
            model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
            if len(y) >= 10:
                try:
                    sc = cross_val_score(model, X, y, cv=5, scoring="r2")
                    print(f"{name}: cross-validated R^2 = {sc.mean():.3f}")
                except Exception:
                    pass
            model.fit(X, y)
            preds = model.predict(Xt) if len(test_rows) else []
        for n, p in zip(test_rows, preds):
            guesses[str(n)][name] = float(p)

    print("Estimated training bill (Aws-theano-) for the requested configs:")
    for n in test_rows:
        for k, v in guesses[str(n)].items():
            print(f"  row {n}: {k} ~ {v:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
