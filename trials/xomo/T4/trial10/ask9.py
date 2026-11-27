import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from ask1 import load, goal_indices
from ask2 import feature_columns, build_features
from ask4 import goal_vals


def find_strange(path, k=5):
    header, rows = load(path)
    gi = goal_indices(header)
    cols = feature_columns(header, gi)
    X = build_features(header, rows, cols)
    idx, G = [], []
    for n, r in enumerate(rows):
        g = goal_vals(r, gi)
        if g is not None:
            idx.append(n)
            G.append(g)
    if len(idx) < 10:
        return [], {}
    Y = np.log1p(np.maximum(np.array(G, dtype=float), 0))
    sd = Y.std(0)
    sd[sd == 0] = 1.0
    Y = (Y - Y.mean(0)) / sd
    Xi = X[idx]
    oof = np.zeros_like(Y)
    kf = KFold(n_splits=min(10, len(idx)), shuffle=True, random_state=1)
    for tr, te in kf.split(Xi):
        m = RandomForestRegressor(n_estimators=150, random_state=1, n_jobs=1)
        m.fit(Xi[tr], Y[tr])
        oof[te] = m.predict(Xi[te])
    res = Y - oof
    rs = res.std(0)
    rs[rs == 0] = 1.0
    score = np.sqrt(((res / rs) ** 2).mean(1))
    order = np.argsort(-score)
    scores = {idx[i]: float(score[i]) for i in order[:k]}
    return [idx[i] for i in order[:k]], scores


def main():
    path = sys.argv[1]
    top, scores = find_strange(path)
    print("Plans whose goals (effort, months, defects, risks) fit worst with what a model "
          "learned from their inputs (cross-validated residuals), strangest first:")
    for n in top:
        print(f"row {n}: strangeness={scores[n]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
