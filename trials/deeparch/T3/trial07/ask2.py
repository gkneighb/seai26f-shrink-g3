import sys
import json
import csv
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def to_float(v):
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

    train_x, train_y, test = [], {g: [] for g in goal_idx}, []
    trainX_by_goal = {g: [] for g in goal_idx}
    test_rows = []
    for n, row in enumerate(rows):
        gv = [to_float(row[g]) if row[g].strip() != "?" else None for g in goal_idx]
        x = [to_float(row[i]) if row[i].strip() != "?" else None for i in feat_idx]
        if all(v is None for v in gv):
            test_rows.append((n, x))
        else:
            for g, v in zip(goal_idx, gv):
                if v is not None:
                    trainX_by_goal[g].append(x)
                    train_y[g].append(v)

    allx = [x for g in goal_idx for x in trainX_by_goal[g]]
    nf = len(feat_idx)
    med = np.zeros(nf)
    for j in range(nf):
        vals = [x[j] for x in allx if x[j] is not None]
        med[j] = np.median(vals) if vals else 0.0

    def prep(X):
        return np.array([[med[j] if x[j] is None else x[j] for j in range(nf)] for x in X], float)

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_score

    guesses = {}
    models = {}
    for g in goal_idx:
        X = prep(trainX_by_goal[g])
        y = np.array(train_y[g])
        if len(y) == 0:
            continue
        m = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        if len(y) >= 10:
            try:
                s = cross_val_score(m, X, y, cv=5, scoring="r2")
                print(f"{header[g]}: cross-validated R2 = {s.mean():.3f}")
            except Exception:
                pass
        m.fit(X, y)
        models[g] = m

    for n, x in test_rows:
        xp = prep([x])
        guesses[str(n)] = {header[g]: float(models[g].predict(xp)[0]) for g in models}

    for k, v in guesses.items():
        for name, val in v.items():
            print(f"Row {k}: estimated {name} = {val:.2f}")

    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
