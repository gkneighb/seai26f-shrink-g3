import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def main(path, only=None):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, data = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    gidx = [header.index(g) for g in goals]
    fidx = [i for i, c in enumerate(header)
            if c not in goals and not c.endswith("X")]

    train, test = [], []
    for n, r in enumerate(data):
        if all(r[i].strip() == "?" for i in gidx):
            test.append(n)
        elif all(to_float(r[i]) is not None for i in gidx):
            train.append(n)

    def feats(r):
        out = []
        for i in fidx:
            v = to_float(r[i])
            out.append(v if v is not None else 0.0)
        return out

    X = np.array([feats(data[n]) for n in train]) if train else np.zeros((0, len(fidx)))
    guesses = {}
    for g, gi in zip(goals, gidx):
        if len(train) == 0:
            for n in test:
                guesses.setdefault(str(n), {})[g] = 0.0
            continue
        y = np.array([int(to_float(data[n][gi]) > 0.5) for n in train])
        for n in test:
            guesses.setdefault(str(n), {})
        if len(set(y)) < 2:
            for n in test:
                guesses[str(n)][g] = float(y[0])
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=1,
                                     class_weight="balanced", min_samples_leaf=2)
        clf.fit(X, y)
        if test:
            Xt = np.array([feats(data[n]) for n in test])
            p = clf.predict_proba(Xt)[:, list(clf.classes_).index(1)]
            for n, pv in zip(test, p):
                guesses[str(n)][g] = round(float(pv), 4)

    print("Estimated probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for n in test:
        d = guesses[str(n)]
        print("row", n, d)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1])
