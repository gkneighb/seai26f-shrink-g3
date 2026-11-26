import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return float("nan")
    if v.lower() == "true":
        return 1.0
    if v.lower() == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return float("nan")


def build(header, rows):
    import numpy as np
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feats] for r in rows])
    Y = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals] for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X, Y, goals, feats


def predict_probs(X, y):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict
    known = ~np.isnan(y)
    prob = np.zeros(len(y))
    yk = y[known].astype(int)
    if len(set(yk)) < 2:
        prob[:] = float(yk.mean()) if len(yk) else 0.0
        return prob
    clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                 class_weight="balanced", min_samples_leaf=2)
    minc = min(np.bincount(yk))
    if minc >= 3:
        cv = min(5, minc)
        prob[known] = cross_val_predict(clf, X[known], yk, cv=cv, method="predict_proba")[:, 1]
    clf.fit(X[known], yk)
    if (~known).any():
        prob[~known] = clf.predict_proba(X[~known])[:, 1]
    if minc < 3:
        prob[known] = clf.predict_proba(X[known])[:, 1]
    return prob


def main():
    import numpy as np
    path = sys.argv[1]
    header, rows = load(path)
    X, Y, goals, feats = build(header, rows)
    n = len(rows)
    allowed = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for tok in a.replace(",", " ").replace("[", " ").replace("]", " ").split():
                try:
                    k = int(tok)
                    if 0 <= k < n:
                        sel.append(k)
                except ValueError:
                    pass
        if sel:
            allowed = sorted(set(sel))

    score = np.zeros(n)
    for j in range(len(goals)):
        y = Y[:, j]
        p = predict_probs(X, y)
        known = ~np.isnan(y)
        s = np.where(known, y, p)
        score += s + 0.1 * p
    order = sorted(allowed, key=lambda i: (-score[i], i))
    top = order[:5]

    print("Smelliest methods (rows numbered from 0), ranked by Is_LM+ and Is_FE+ labels, "
          "ties broken by a model's smell probability:")
    names = [header[g] for g in goals]
    for r in top:
        labs = ", ".join(f"{nm}={Y[r, k]:g}" for k, nm in enumerate(names))
        print(f"row {r}: score={score[r]:.3f} ({labs})")
    print("RESULT " + json.dumps({"best": [int(r) for r in top]}))


if __name__ == "__main__":
    main()
