import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1 if h.endswith("-") else -1))
        else:
            feats.append(i)
    X = np.full((len(rows), len(feats)), np.nan)
    for j, c in enumerate(feats):
        numeric = header[c][0].isupper()
        cats = {}
        for k, row in enumerate(rows):
            v = row[c].strip() if c < len(row) else "?"
            if v == "?" or v == "":
                continue
            if numeric:
                try:
                    X[k, j] = float(v)
                    continue
                except ValueError:
                    pass
            X[k, j] = cats.setdefault(v, len(cats))
    keep = [j for j in range(X.shape[1]) if not np.all(np.isnan(X[:, j]))]
    X = X[:, keep]
    G = np.full((len(rows), len(goals)), np.nan)
    for k, row in enumerate(rows):
        for j, (c, sgn) in enumerate(goals):
            try:
                G[k, j] = sgn * float(row[c])
            except (ValueError, IndexError):
                pass
    return X, G


def fill(X, ref):
    med = np.nanmedian(ref, axis=0) if len(ref) else np.zeros(X.shape[1])
    med = np.where(np.isnan(med), 0, med)
    Y = X.copy()
    idx = np.where(np.isnan(Y))
    Y[idx] = med[idx[1]]
    return Y


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    S = (G - lo) / rng
    return np.nanmean(S, axis=1)


def run(path):
    header, rows = load(path)
    X, G = build(header, rows)
    n = len(rows)
    flagged = []
    model = None
    thr = None
    last_fit = 0
    warm = 12
    for i in range(n):
        if i >= warm:
            if model is None or i - last_fit >= 5:
                s = scores(G[:i])
                ok = ~np.isnan(s)
                Xh = fill(X[:i], X[:i])
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(Xh[ok], s[ok])
                thr = np.quantile(model.predict(Xh[ok]), 0.25)
                last_fit = i
                med_ref = X[:i]
            xi = fill(X[i:i + 1], med_ref if False else X[:i])
            if model.predict(xi)[0] <= thr:
                flagged.append(i)
    print("Rows seen: %d; flagged %d as likely top-quarter plans on arrival." % (n, len(flagged)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
