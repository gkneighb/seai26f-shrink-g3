import sys
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float


def features_and_goals(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X")
             and not h.endswith("+") and not h.endswith("-")]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feats]
                  for r in rows], dtype=float).reshape(len(rows), len(feats))
    X = np.nan_to_num(X, nan=0.0)
    G = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals]
                  for r in rows], dtype=float).reshape(len(rows), len(goals))
    return X, G


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    out = []
    for r in rows:
        def get(name):
            i = idx.get(name)
            return to_float(r[i]) if i is not None and i < len(r) else 0.0
        vals = [get("LOC_method") / 100.0, get("CYCLO_method") / 20.0,
                get("ATFD_method") / 5.0, get("FDP_method") / 5.0,
                get("MAXNESTING_method") / 5.0, get("CINT_method") / 20.0]
        out.append(sum(v for v in vals if not np.isnan(v)))
    return np.array(out)


def run_stream(header, rows, warm=20, refit=10):
    X, G = features_and_goals(header, rows)
    H = heuristic(header, rows)
    gsum = np.nansum(G, axis=1)
    known = ~np.all(np.isnan(G), axis=1) if G.shape[1] else np.zeros(len(rows), bool)
    flagged = []
    model = None
    thr = None
    last_fit = -1
    seen = []  # indices of earlier rows with known goals
    for n in range(len(rows)):
        flag = False
        if len(seen) >= warm:
            if model is None or len(seen) - last_fit >= refit:
                tr = np.array(seen)
                y = gsum[tr] + 0.01 * np.tanh(H[tr])
                model = RandomForestRegressor(n_estimators=100, random_state=0,
                                              oob_score=True, min_samples_leaf=2,
                                              n_jobs=1)
                model.fit(X[tr], y)
                oob = np.asarray(model.oob_prediction_)
                oob = oob[np.isfinite(oob)]
                thr = np.quantile(oob, 0.75) if len(oob) else None
                last_fit = len(seen)
            if thr is not None:
                p = model.predict(X[n:n + 1])[0]
                flag = p >= thr and p > 0.01 * 0 + np.min(gsum[seen]) + 1e-9
        elif len(seen) >= 5:
            prev = H[seen]
            flag = H[n] >= np.quantile(prev, 0.75)
        if flag:
            flagged.append(n)
        if known[n]:
            seen.append(n)
    return flagged, gsum


def main():
    header, rows = load(sys.argv[1])
    flagged, gsum = run_stream(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders:")
    for n in flagged:
        print(f"row {n}: smells={gsum[n]:.0f}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
