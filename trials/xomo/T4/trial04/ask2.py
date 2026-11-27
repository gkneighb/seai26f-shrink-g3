import sys
import json

import numpy as np

from ask1 import load, goal_columns, to_num


def feature_columns(header):
    goal_idx = {i for i, _ in goal_columns(header)}
    cols = []
    for i, h in enumerate(header):
        if i in goal_idx or h.endswith("X"):
            continue
        cols.append(i)
    return cols


def build_features(header, data, cols):
    X = []
    for i in cols:
        h = header[i]
        raw = [r[i].strip() if i < len(r) else "?" for r in data]
        if h[:1].isupper():
            col = [to_num(v) for v in raw]
        else:
            cats = {}
            col = []
            for v in raw:
                if v in ("?", ""):
                    col.append(None)
                else:
                    col.append(float(cats.setdefault(v, len(cats))))
        known = [v for v in col if v is not None]
        if not known:
            continue
        med = float(np.median(known))
        X.append([med if v is None else v for v in col])
    if not X:
        return np.zeros((len(data), 1))
    return np.array(X, dtype=float).T


def guess(header, data):
    goals = goal_columns(header)
    gi = [i for i, _ in goals]
    vals = [[to_num(r[i]) if i < len(r) else None for i in gi] for r in data]
    targets = [r for r, v in enumerate(vals) if all(x is None for x in v)]
    if not targets or not goals:
        return {}
    cols = feature_columns(header)
    X = build_features(header, data, cols)
    out = {r: {} for r in targets}
    for k, i in enumerate(gi):
        train = [r for r, v in enumerate(vals) if v[k] is not None]
        if not train:
            for r in targets:
                out[r][header[i]] = 0.0
            continue
        y = np.array([vals[r][k] for r in train])
        if len(train) < 5:
            pred = [float(np.median(y))] * len(targets)
        else:
            from sklearn.ensemble import RandomForestRegressor
            m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
            m.fit(X[train], y)
            pred = m.predict(X[targets])
        for r, p in zip(targets, pred):
            out[r][header[i]] = round(float(p), 4)
    return out


def main():
    header, data = load(sys.argv[1])
    res = guess(header, data)
    print("Guessed goals for plans with no costed goals (random forest trained on costed rows):")
    for r in sorted(res):
        print(f"row {r}: " + ", ".join(f"{k}={v}" for k, v in res[r].items()))
    print("RESULT " + json.dumps({"guesses": {str(r): res[r] for r in sorted(res)}}))


if __name__ == "__main__":
    main()
