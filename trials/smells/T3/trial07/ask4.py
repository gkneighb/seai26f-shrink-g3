import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    keep = [i for i, h in enumerate(header)
            if not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    X = np.full((len(rows), len(keep)), np.nan)
    Y = np.zeros(len(rows))
    for n, row in enumerate(rows):
        for j, i in enumerate(keep):
            try:
                X[n, j] = float(row[i])
            except (ValueError, IndexError):
                pass
        s = 0.0
        for g in goals:
            try:
                s += float(row[g])
            except (ValueError, IndexError):
                pass
        Y[n] = s
    return X, Y


def fit(X, y):
    m = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, oob_score=True,
                              bootstrap=True, random_state=0, n_jobs=1)
    m.fit(X, y)
    oob = np.where(np.isnan(m.oob_prediction_), 0, m.oob_prediction_) if hasattr(m, "oob_prediction_") else m.predict(X)
    return m, oob


def run(path, only=None):
    X, Y = load(path)
    X = np.nan_to_num(X, nan=-1.0)
    idx = list(range(len(Y))) if not only else [i for i in only if 0 <= i < len(Y)]
    flagged = []
    model = None
    thr = None
    warm = 20
    hx, hy = [], []
    for k, i in enumerate(idx):
        if k >= warm:
            if model is None or (k - warm) % 10 == 0:
                try:
                    model, oob = fit(np.array(hx), np.array(hy))
                    thr = np.percentile(oob, 75)
                except Exception:
                    model = None
            if model is not None:
                p = model.predict(X[i:i + 1])[0]
                if p >= thr and p > min(hy) + 1e-9:
                    flagged.append(i)
        hx.append(X[i])
        hy.append(Y[i])
    hit = np.mean([Y[i] for i in flagged]) if flagged else 0
    print(f"Rows seen: {len(idx)}; flagged: {len(flagged)}; "
          f"mean smell score of flagged: {hit:.2f} vs overall {Y[idx].mean() if idx else 0:.2f}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    run(sys.argv[1], only)
