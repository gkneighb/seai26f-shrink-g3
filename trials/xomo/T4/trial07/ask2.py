import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float


def feature_columns(header):
    gi = set(goal_indices(header))
    return [i for i, h in enumerate(header)
            if i not in gi and not h.endswith("X") and not h.endswith("-") and not h.endswith("+")]


def build_features(header, data):
    cols = feature_columns(header)
    mats = []
    for i in cols:
        raw = [r[i].strip() if i < len(r) else "?" for r in data]
        if header[i][:1].isupper():
            v = np.array([np.nan if to_float(x) is None else to_float(x) for x in raw], dtype=float)
            mats.append(v.reshape(-1, 1))
        else:
            cats = sorted({x for x in raw if x not in ("?", "")})
            for c in cats:
                mats.append(np.array([1.0 if x == c else 0.0 for x in raw]).reshape(-1, 1))
    if not mats:
        return np.zeros((len(data), 1))
    return np.hstack(mats)


def guess(path):
    header, data = load(path)
    gi = goal_indices(header)
    X = build_features(header, data)
    train, target = [], []
    for n, r in enumerate(data):
        vals = [to_float(r[i]) if i < len(r) else None for i in gi]
        if all(v is None for v in vals):
            target.append(n)
        elif all(v is not None for v in vals):
            train.append((n, vals))
    guesses = {}
    if not target:
        return header, gi, guesses
    # impute using training medians
    tr_idx = [n for n, _ in train]
    base = X[tr_idx] if tr_idx else X
    med = np.nanmedian(np.where(np.isnan(base), np.nan, base), axis=0) if base.size else np.zeros(X.shape[1])
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    if train:
        Y = np.array([v for _, v in train], dtype=float)
        model = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=1)
        model.fit(Xf[tr_idx], Y)
        P = model.predict(Xf[target])
    else:
        P = np.zeros((len(target), len(gi)))
    for k, n in enumerate(target):
        guesses[str(n)] = {header[i]: float(P[k][j]) for j, i in enumerate(gi)}
    return header, gi, guesses


def main():
    header, gi, guesses = guess(sys.argv[1])
    print("Guessed goals for unevaluated plans (random forest trained on costed rows):")
    for n, g in guesses.items():
        print(f"row {n}: " + ", ".join(f"{k}={v:.3f}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
