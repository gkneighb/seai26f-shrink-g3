import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def tofloat(v):
    try:
        return float(v)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    gidx = [header.index(g) for g in goals]
    ignore = {i for i, c in enumerate(header) if c.endswith("X")}
    fidx = [i for i in range(len(header)) if i not in gidx and i not in ignore]

    train, test = [], []
    for n, row in enumerate(rows):
        gv = [row[i].strip() for i in gidx]
        if all(v == "?" for v in gv):
            test.append(n)
        elif all(v != "?" for v in gv):
            train.append(n)

    def feat(row):
        out = []
        for i in fidx:
            v = row[i].strip()
            if v.lower() in ("true", "false"):
                x = 1.0 if v.lower() == "true" else 0.0
            else:
                x = tofloat(v)
            out.append(0.0 if x is None else x)
        return out

    guesses = {}
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([feat(rows[n]) for n in train])
        for g, gi in zip(goals, gidx):
            y = np.array([int(float(rows[n][gi])) for n in train])
            for n in test:
                guesses.setdefault(str(n), {})
            if len(set(y)) < 2:
                p = {n: float(y[0]) if len(y) else 0.0 for n in test}
            else:
                m = RandomForestClassifier(n_estimators=200, random_state=0,
                                           class_weight="balanced", min_samples_leaf=2)
                m.fit(X, y)
                if test:
                    pr = m.predict_proba(np.array([feat(rows[n]) for n in test]))
                    cls = list(m.classes_)
                    k = cls.index(1)
                    p = {n: float(pr[j][k]) for j, n in enumerate(test)}
                else:
                    p = {}
            for n in test:
                guesses[str(n)][g] = round(p[n], 4)
    except Exception:
        for n in test:
            guesses[str(n)] = {g: 0.0 for g in goals}

    print("Estimated probability (0-1) that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for n in test:
        print(f"row {n}: {guesses[str(n)]}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
