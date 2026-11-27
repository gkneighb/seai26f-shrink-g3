import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def main():
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    path = sys.argv[1]
    header, rows = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    gidx = [header.index(g) for g in goals]
    ignore = [i for i, c in enumerate(header) if c.endswith("X")]
    fidx = [i for i in range(len(header)) if i not in gidx and i not in ignore]

    def feats(row):
        out = []
        for i in fidx:
            v = num(row[i]) if i < len(row) else None
            out.append(v if v is not None else 0.0)
        return out

    def is_unknown(row):
        return all(row[i].strip() == "?" for i in gidx)

    train = [r for r in rows if not any(r[i].strip() == "?" for i in gidx)]
    test = [(n, r) for n, r in enumerate(rows) if is_unknown(r)]

    guesses = {}
    models = {}
    X = np.array([feats(r) for r in train]) if train else None
    for g, gi in zip(goals, gidx):
        if X is None or len(train) == 0:
            models[g] = None
            continue
        y = np.array([int(float(r[gi])) for r in train])
        if len(set(y)) < 2:
            models[g] = float(y[0])
        else:
            m = RandomForestClassifier(n_estimators=200, random_state=1,
                                       class_weight="balanced", min_samples_leaf=2)
            m.fit(X, y)
            models[g] = m

    for n, r in test:
        x = np.array([feats(r)])
        d = {}
        for g in goals:
            m = models[g]
            if m is None:
                d[g] = 0.0
            elif isinstance(m, float):
                d[g] = m
            else:
                p = m.predict_proba(x)[0]
                cls = list(m.classes_)
                d[g] = float(p[cls.index(1)]) if 1 in cls else 0.0
        guesses[str(n)] = d

    print("Estimated probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for k, d in guesses.items():
        print("row", k, {a: round(b, 3) for a, b in d.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
