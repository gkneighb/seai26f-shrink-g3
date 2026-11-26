import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tofloat(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def setup(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, 1.0 if h.endswith("+") else -1.0))
        elif h.endswith("X"):
            continue
        elif h[0].isupper():
            feats.append(i)
    return goals, feats


def scores(G):
    # G: goals oriented so lower is better; distance to ideal after min-max
    lo, hi = np.nanmin(G, axis=0), np.nanmax(G, axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    N = (G - lo) / span
    N = np.where(np.isnan(N), 0.5, N)
    return np.sqrt((N ** 2).sum(axis=1) / G.shape[1])


def run(path, show=None):
    header, rows = load(path)
    goals, feats = setup(header)
    X = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in feats] for r in rows])
    G = np.array([[g[1] * -1 * tofloat(r[g[0]]) if g[1] > 0 else tofloat(r[g[0]])
                   for g in goals] for r in rows])
    # for maximised goals sign flipped so lower is better
    flagged = []
    model = None
    thresh = None
    med = None
    warm = 20
    last_fit = 0
    for n in range(len(rows)):
        if n >= warm:
            if model is None or n - last_fit >= 5:
                Xh = X[:n]
                med = np.nanmedian(Xh, axis=0)
                med = np.where(np.isnan(med), 0, med)
                Xi = np.where(np.isnan(Xh), med, Xh)
                y = scores(G[:n])
                model = RandomForestRegressor(n_estimators=100, oob_score=True,
                                              min_samples_leaf=2, random_state=0, n_jobs=1)
                model.fit(Xi, y)
                thresh = np.quantile(model.oob_prediction_, 0.25)
                last_fit = n
            x = np.where(np.isnan(X[n]), med, X[n]).reshape(1, -1)
            if model.predict(x)[0] <= thresh:
                flagged.append(n)
    return flagged, len(rows)


def main():
    path = sys.argv[1]
    show = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    flagged, total = run(path, show)
    print(f"Processed {total} plans in arrival order; flagged {len(flagged)} as likely top-quarter.")
    if show:
        for r in show:
            print(f"Row {r}: {'LIKELY BEST' if r in flagged else 'not flagged'}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
