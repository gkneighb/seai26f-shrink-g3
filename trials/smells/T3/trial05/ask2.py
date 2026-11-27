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
    try:
        return float(v)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    gidx = [header.index(g) for g in goals]
    ignore = {i for i, c in enumerate(header) if c.endswith("X")}
    fidx = [i for i, c in enumerate(header)
            if i not in gidx and i not in ignore and c[:1].isupper()]

    train_X, train_Y, test = [], [], []
    for n, r in enumerate(rows):
        gv = [r[i].strip() if i < len(r) else "?" for i in gidx]
        feats = [to_float(r[i]) if i < len(r) else None for i in fidx]
        if all(g == "?" for g in gv):
            test.append((n, feats))
        elif all(to_float(g) is not None for g in gv):
            train_X.append(feats)
            train_Y.append([float(g) for g in gv])

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    # impute with column medians
    A = np.array([[np.nan if v is None else v for v in f] for f in train_X], dtype=float) if train_X else np.zeros((0, len(fidx)))
    med = np.nanmedian(A, axis=0) if len(A) else np.zeros(len(fidx))
    med = np.where(np.isnan(med), 0, med)

    def fill(M):
        M = M.copy()
        for j in range(M.shape[1]):
            m = np.isnan(M[:, j])
            M[m, j] = med[j]
        return M

    guesses = {}
    if len(A):
        A = fill(A)
    Y = np.array(train_Y)
    T = fill(np.array([[np.nan if v is None else v for v in f] for _, f in test], dtype=float)) if test else None

    preds = {}
    for k, g in enumerate(goals):
        y = Y[:, k].astype(int) if len(Y) else np.array([])
        if len(set(y)) < 2:
            p = [float(y[0]) if len(y) else 0.0] * len(test)
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                         class_weight="balanced", min_samples_leaf=2)
            clf.fit(A, y)
            classes = list(clf.classes_)
            pr = clf.predict_proba(T)[:, classes.index(1)] if test else []
            p = [float(x) for x in pr]
        preds[g] = p

    for i, (n, _) in enumerate(test):
        guesses[str(n)] = {g: preds[g][i] for g in goals}

    print("Estimated probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for n, d in guesses.items():
        lm = d.get("Is_LM+", 0)
        fe = d.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {n}: LM={lm:.2f} FE={fe:.2f} -> {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
