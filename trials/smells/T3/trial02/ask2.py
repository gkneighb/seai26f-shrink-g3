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
    except (ValueError, TypeError):
        return None


def main(path, only=None):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, rows = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    goal_idx = [header.index(g) for g in goals]
    feat_idx = [i for i, c in enumerate(header)
                if i not in goal_idx and not c.endswith("X")]

    def feats(r):
        out = []
        for i in feat_idx:
            v = to_float(r[i]) if i < len(r) else None
            out.append(np.nan if v is None else v)
        return out

    train, test = [], []
    for n, r in enumerate(rows):
        gv = [r[i] if i < len(r) else "?" for i in goal_idx]
        if all(g.strip() == "?" for g in gv):
            test.append(n)
        else:
            train.append(n)

    X = np.array([feats(rows[n]) for n in train], dtype=float)
    med = np.nanmedian(X, axis=0) if len(X) else None
    if med is not None:
        med = np.where(np.isnan(med), 0, med)

    def fill(A):
        A = np.array(A, dtype=float)
        idx = np.where(np.isnan(A))
        A[idx] = med[idx[1]]
        return A

    guesses = {}
    if len(X):
        X = fill(X)
    Xt = fill([feats(rows[n]) for n in test]) if test else None

    for g, gi in zip(goals, goal_idx):
        ys, keep = [], []
        for k, n in enumerate(train):
            v = to_float(rows[n][gi])
            if v is not None:
                ys.append(int(v > 0.5))
                keep.append(k)
        preds = None
        if test:
            if len(set(ys)) < 2:
                const = float(ys[0]) if ys else 0.0
                preds = [const] * len(test)
            else:
                clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                             class_weight="balanced", n_jobs=-1)
                clf.fit(X[keep], ys)
                p = clf.predict_proba(Xt)[:, list(clf.classes_).index(1)]
                preds = [1.0 if x >= 0.5 else 0.0 for x in p]
        for k, n in enumerate(test):
            guesses.setdefault(str(n), {})[g] = preds[k]

    print(f"Trained on {len(train)} labelled methods; guessing {len(test)} new methods.")
    for n in test:
        d = guesses[str(n)]
        lm = d.get("Is_LM+", 0)
        fe = d.get("Is_FE+", 0)
        if lm and fe:
            label = "both long method and feature envy"
        elif lm:
            label = "long method"
        elif fe:
            label = "feature envy"
        else:
            label = "neither"
        print(f"Row {n}: {label}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
