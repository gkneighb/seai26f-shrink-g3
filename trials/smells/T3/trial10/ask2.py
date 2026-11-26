import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(v):
    try:
        return float(v)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    goal_names = [header[i] for i in goals]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    train, test = [], []
    for n, row in enumerate(rows):
        gv = [row[i] for i in goals]
        if all(v.strip() == "?" for v in gv):
            test.append(n)
        else:
            train.append(n)

    def fvec(row):
        out = []
        for i in feats:
            v = tofloat(row[i].strip())
            out.append(v if v is not None else 0.0)
        return out

    guesses = {}
    try:
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np
        X = np.array([fvec(rows[n]) for n in train])
        for gi, name in zip(goals, goal_names):
            ys = [tofloat(rows[n][gi].strip()) for n in train]
            idx = [k for k, y in enumerate(ys) if y is not None]
            y = np.array([int(ys[k]) for k in idx])
            Xi = X[idx]
            for n in test:
                guesses.setdefault(str(n), {})
            if len(set(y)) < 2:
                p = float(y[0]) if len(y) else 0.0
                for n in test:
                    guesses[str(n)][name] = p
                continue
            m = RandomForestClassifier(n_estimators=200, random_state=1,
                                       class_weight="balanced", min_samples_leaf=2)
            m.fit(Xi, y)
            if test:
                P = m.predict_proba(np.array([fvec(rows[n]) for n in test]))
                cl = list(m.classes_)
                c1 = cl.index(1) if 1 in cl else None
                for n, p in zip(test, P):
                    guesses[str(n)][name] = float(p[c1]) if c1 is not None else 0.0
    except Exception:
        for n in test:
            guesses[str(n)] = {name: 0.0 for name in goal_names}

    print("Estimated probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for n in test:
        g = guesses[str(n)]
        print("row", n, {k: round(v, 3) for k, v in g.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
