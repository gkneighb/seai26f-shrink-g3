import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num


def build(header, data):
    gi = goal_indices(header)
    feat = [i for i, h in enumerate(header)
            if i not in gi and not h.endswith("X") and h[:1].isupper()]
    return gi, feat


def vec(row, feat):
    return [to_num(row[i]) if i < len(row) else None for i in feat]


def guess(header, data):
    gi, feat = build(header, data)
    train, test = [], []
    for n, r in enumerate(data):
        g = [to_num(r[i]) if i < len(r) else None for i in gi]
        if all(v is None for v in g):
            test.append(n)
        elif all(v is not None for v in g):
            train.append(n)
    out = {}
    if not test:
        return out
    X = np.array([[np.nan if v is None else v for v in vec(data[n], feat)] for n in train], float)
    Y = np.array([[to_num(data[n][i]) for i in gi] for n in train], float)
    Xt = np.array([[np.nan if v is None else v for v in vec(data[n], feat)] for n in test], float)
    if len(train) == 0:
        for n in test:
            out[str(n)] = {header[i]: 0.0 for i in gi}
        return out
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    Xt = np.where(np.isnan(Xt), med, Xt)
    preds = None
    try:
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2)
        m.fit(X, Y)
        preds = m.predict(Xt)
    except Exception:
        preds = np.tile(Y.mean(axis=0), (len(test), 1))
    for k, n in enumerate(test):
        out[str(n)] = {header[i]: float(preds[k][j]) for j, i in enumerate(gi)}
    return out


def main():
    header, data = load(sys.argv[1])
    g = guess(header, data)
    print("Guessed goals for uncosted plans (random forest trained on costed rows):")
    for n, d in g.items():
        print(n, {k: round(v, 2) for k, v in d.items()})
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main()
