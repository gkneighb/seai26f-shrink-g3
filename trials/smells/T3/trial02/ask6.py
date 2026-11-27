import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return float("nan")


def analyse(path, ia, ib):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]

    X = np.array([[to_float(r[i]) for i in feats] for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    Y = np.array([[to_float(r[i]) * (1 if header[i].endswith("+") else -1)
                   for i in goals] for r in rows], dtype=float)
    Y = np.nan_to_num(Y)

    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(X, Y)
    pred = model.predict(X[[ia, ib]]).sum(axis=1)
    actual = Y[[ia, ib]].sum(axis=1)

    if actual[0] != actual[1]:
        better = "a" if actual[0] > actual[1] else "b"
    else:
        better = "a" if pred[0] >= pred[1] else "b"

    std = X.std(axis=0)
    std[std == 0] = 1.0
    imp = model.feature_importances_
    score = imp * np.abs(X[ia] - X[ib]) / std
    order = np.argsort(-score)
    chosen = [k for k in order if score[k] > 0][:5]

    print("Row a (%d) goals: %s | model score %.3f" %
          (ia, {header[i]: rows[ia][i] for i in goals}, pred[0]))
    print("Row b (%d) goals: %s | model score %.3f" %
          (ib, {header[i]: rows[ib][i] for i in goals}, pred[1]))
    print("Row %s is more smelly (better for finding smells)." % better)
    print("Main differing metrics (weighted by importance in a model of the smells):")
    reasons = []
    for k in chosen:
        c = feats[k]
        print("  %s: a=%s, b=%s (importance %.3f)" %
              (header[c], rows[ia][c], rows[ib][c], imp[k]))
        reasons.append({"column": header[c], "a": rows[ia][c], "b": rows[ib][c]})
    print("Authors can act on these by reducing size, complexity, coupling "
          "(e.g. foreign data access) in the flagged method.")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    ia = int(sys.argv[2])
    ib = int(sys.argv[3])
    result = analyse(path, ia, ib)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
