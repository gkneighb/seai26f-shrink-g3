import sys, csv, json
import numpy as np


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


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal_idx[0]
    sign = 1.0 if header[gi].endswith("-") else -1.0
    feat = [i for i, h in enumerate(header)
            if i not in goal_idx and not h.endswith("X")]
    X = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in feat] for r in rows])
    y = np.array([tofloat(r[gi]) if gi < len(r) else np.nan for r in rows]) * sign

    flagged = []
    seen_idx = []
    model = None
    last_fit = 0
    warm = 12
    for n in range(len(rows)):
        known = [j for j in seen_idx if not np.isnan(y[j])]
        if len(known) >= warm:
            if model is None or len(known) - last_fit >= (1 if len(known) < 50 else 10):
                Xt = X[known]
                med = np.nanmedian(Xt, axis=0)
                med = np.where(np.isnan(med), 0, med)
                Xf = np.where(np.isnan(Xt), med, Xt)
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(Xf, y[known])
                last_fit = len(known)
                cur_med = med
            xr = np.where(np.isnan(X[n]), cur_med, X[n]).reshape(1, -1)
            pred = model.predict(xr)[0]
            thr = np.quantile(y[known], 0.25)
            if pred <= thr:
                flagged.append(n)
        seen_idx.append(n)

    print(f"Processed {len(rows)} configs in arrival order; flagged {len(flagged)} as likely cheap "
          f"(predicted to be in the lowest-cost quarter).")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
