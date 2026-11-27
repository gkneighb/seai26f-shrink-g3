import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        elif h[0].isupper():
            feats.append(i)

    def num(v):
        try:
            return float(v)
        except Exception:
            return np.nan

    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in feats] for r in data], float).reshape(len(data), len(feats))
    keep = [j for j in range(X.shape[1]) if not np.all(np.isnan(X[:, j]))]
    X = X[:, keep]
    Y = np.array([[num(r[i]) if i < len(r) else np.nan for i in goals] for r in data], float)
    sign = np.array([1.0 if header[i].endswith("-") else -1.0 for i in goals])
    return X, Y * sign, len(data)


def scores(Y):
    lo = np.nanmin(Y, axis=0)
    hi = np.nanmax(Y, axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    N = (Y - lo) / rng
    return np.nanmean(N, axis=1)


def run(path):
    X, Y, n = load(path)
    flagged = []
    model = None
    thr = None
    med = None
    warm = 20
    for i in range(n):
        if i >= warm and (model is None or i % 10 == 0):
            s = scores(Y[:i])
            ok = ~np.isnan(s)
            med = np.nanmedian(X[:i], axis=0)
            med = np.where(np.isnan(med), 0, med)
            Xt = np.where(np.isnan(X[:i]), med, X[:i])
            model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                          oob_score=True, bootstrap=True,
                                          random_state=0, n_jobs=-1)
            model.fit(Xt[ok], s[ok])
            oob = model.oob_prediction_
            thr = np.quantile(oob, 0.25)
        if model is not None:
            x = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
            if model.predict(x)[0] <= thr:
                flagged.append(i)
    return flagged, n


def main():
    path = sys.argv[1]
    flagged, n = run(path)
    print("Rows processed: %d; flagged as likely top-quarter: %d" % (n, len(flagged)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
