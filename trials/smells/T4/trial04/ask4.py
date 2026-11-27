import sys
import json

from ask1 import load, build


def online_flags(path, warmup=20, refit_every=20):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    X, goals, feats = build(header, rows)
    n = len(rows)
    if n == 0:
        return header, []
    F = X[:, feats]
    y = np.zeros(n)
    for g in goals:
        y += np.nan_to_num(X[:, g], nan=0.0)

    flagged = []
    model = None
    med = None
    thr = None
    last_fit = -1
    for i in range(n):
        if i >= warmup and (model is None or i - last_fit >= refit_every):
            H = F[:i].copy()
            med = np.nanmedian(H, axis=0)
            med = np.where(np.isnan(med), 0, med)
            idx = np.where(np.isnan(H))
            H[idx] = med[idx[1]]
            yh = y[:i]
            if len(set(yh.tolist())) > 1:
                m = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1,
                                          min_samples_leaf=3, oob_score=True)
                m.fit(H, yh)
                oob = np.nan_to_num(m.oob_prediction_)
                thr = float(np.quantile(oob, 0.75))
                model = m
            else:
                model = None
            last_fit = i
        if model is not None and i >= warmup:
            x = F[i].copy()
            bad = np.isnan(x)
            x[bad] = med[bad]
            p = float(model.predict(x.reshape(1, -1))[0])
            if p >= thr and p > 0:
                flagged.append(i)
    return header, flagged


def main():
    path = sys.argv[1]
    header, flagged = online_flags(path)
    print("Methods flagged as likely worst offenders on arrival (rows numbered from 0):")
    print("  " + (", ".join(str(r) for r in flagged) if flagged else "none"))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
