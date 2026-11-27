import sys
import json

from ask1 import load, build


def fit_models(X, goals, feats):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    F = X[:, feats].copy()
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(F))
    F[idx] = med[idx[1]]
    models = []
    for g in goals:
        y = (np.nan_to_num(X[:, g], nan=0.0) > 0).astype(int)
        if len(set(y.tolist())) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1,
                                     min_samples_leaf=3)
        clf.fit(F, y)
        models.append(clf)
    return F, med, models


def risk(models, M):
    import numpy as np
    r = np.zeros(len(M))
    for m in models:
        cl = list(m.classes_)
        p = m.predict_proba(M)[:, cl.index(1)]
        r = np.maximum(r, p)
    return r


def suggest(path, row):
    import numpy as np
    header, rows = load(path)
    X, goals, feats = build(header, rows)
    n = len(rows)
    if row < 0 or row >= n:
        return header, {}, "invalid row", None
    F, med, models = fit_models(X, goals, feats)
    actual = [np.nan_to_num(X[row, g], nan=0.0) for g in goals]
    if not any(a > 0 for a in actual):
        return header, {}, "not flagged", None
    if not models:
        return header, {}, "no model", None
    sd = F.std(axis=0)
    sd = np.where(sd == 0, 1, sd)
    x0 = F[row].copy()
    r0 = float(risk(models, x0.reshape(1, -1))[0])
    cands = []
    for k in range(len(feats)):
        u = np.unique(F[:, k])
        if len(u) > 40:
            u = np.unique(np.quantile(F[:, k], np.linspace(0, 1, 41)))
        u = u[u != x0[k]]
        cands.append(u)

    def best_move(x, only_ok):
        best = None
        for k in range(len(feats)):
            u = cands[k]
            if len(u) == 0:
                continue
            M = np.tile(x, (len(u), 1))
            M[:, k] = u
            r = risk(models, M)
            cost = np.abs(u - x0[k]) / sd[k]
            for j in range(len(u)):
                if only_ok:
                    if r[j] < 0.5:
                        key = (cost[j], r[j])
                    else:
                        continue
                else:
                    key = (r[j], cost[j])
                if best is None or key < best[0]:
                    best = (key, k, u[j])
        return best

    # single-column change
    b = best_move(x0, True)
    x = x0.copy()
    if b is not None:
        x[b[1]] = b[2]
    else:
        for _ in range(8):
            b = best_move(x, False)
            if b is None:
                break
            x[b[1]] = b[2]
            if risk(models, x.reshape(1, -1))[0] < 0.5:
                break
        # prune unnecessary changes
        for k in range(len(feats)):
            if x[k] != x0[k]:
                y = x.copy()
                y[k] = x0[k]
                if risk(models, y.reshape(1, -1))[0] < 0.5:
                    x = y
    changes = {}
    for k, c in enumerate(feats):
        if x[k] != x0[k]:
            v = float(x[k])
            changes[header[c]] = int(v) if v == int(v) else v
    ok = risk(models, x.reshape(1, -1))[0] < 0.5
    return header, changes, "ok" if ok else "best effort", (header, feats, x0)


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, changes, status, _ = suggest(path, row)
    if status == "not flagged":
        print(f"Row {row} is not flagged (Is_LM+ and Is_FE+ are both 0); no change needed.")
    elif not changes:
        print(f"No change could be found for row {row} ({status}).")
    else:
        print(f"Smallest change suggested for row {row} to un-flag it ({status}):")
        for k, v in changes.items():
            print(f"  set {k} to {v}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
