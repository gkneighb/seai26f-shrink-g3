import sys
import json
import csv
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def main(path, wanted=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h and h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if h and h[0].isupper() and h[-1] not in "+-X" and h != "DATA"]
    # numeric feature columns
    feats = [i for i in feats if header[i][0].isupper()]

    def is_unknown(row):
        return all(i >= len(row) or row[i].strip() == "?" for i in goals)

    unknown = [k for k, r in enumerate(rows) if is_unknown(r)]
    if wanted:
        pass
    train = [k for k, r in enumerate(rows)
             if all(i < len(r) and to_float(r[i]) is not None for i in goals)]

    # feature matrix with missing -> column median
    X_all = np.full((len(rows), len(feats)), np.nan)
    for k, r in enumerate(rows):
        for j, c in enumerate(feats):
            if c < len(r):
                v = to_float(r[c])
                if v is not None:
                    X_all[k, j] = v
    med = np.nanmedian(X_all[train], axis=0) if train else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X_all))
    X_all[idx] = np.take(med, idx[1])

    guesses = {}
    preds = {}
    if train:
        from sklearn.ensemble import RandomForestRegressor
        Xt = X_all[train]
        for g in goals:
            y = np.array([float(rows[k][g]) for k in train])
            m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2)
            m.fit(Xt, y)
            preds[g] = m
    for k in unknown:
        d = {}
        for g in goals:
            if g in preds:
                d[header[g]] = float(preds[g].predict(X_all[k:k + 1])[0])
            else:
                d[header[g]] = 0.0
        guesses[str(k)] = d

    print("Estimated effort, months, defects and risk for uncosted plans "
          "(random forest trained on %d costed rows):" % len(train))
    for k, d in guesses.items():
        print("row", k, {a: round(b, 2) for a, b in d.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
