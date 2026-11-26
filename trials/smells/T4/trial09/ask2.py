import sys
import json

from ask1 import load, num


def build(header, rows):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    cols = [i for i, h in enumerate(header)
            if h not in goals and h[:1].isupper() and not h.endswith("X")]

    def feat(row):
        out = []
        for i in cols:
            v = num(row[i]) if i < len(row) and row[i] != "?" else None
            out.append(0.0 if v is None else v)
        return out

    def is_unlabeled(row):
        return all(row[i] == "?" for i in gidx)

    train = [r for r in rows if not is_unlabeled(r)
             and all(r[i] != "?" for i in gidx)]
    test = [n for n, r in enumerate(rows) if is_unlabeled(r)]
    guesses = {}
    Xtr = np.array([feat(r) for r in train]) if train else np.zeros((0, len(cols)))
    for g, gi in zip(goals, gidx):
        y = np.array([1 if num(r[gi]) == 1 else 0 for r in train])
        models = None
        if len(y) and 0 < y.sum() < len(y):
            m = RandomForestClassifier(n_estimators=200, random_state=0,
                                       min_samples_leaf=2)
            m.fit(Xtr, y)
            models = m
        for n in test:
            if models is not None:
                p = float(models.predict_proba(np.array([feat(rows[n])]))[0][1])
            else:
                p = float(y.mean()) if len(y) else 0.0
            guesses.setdefault(str(n), {})[g] = p
    return guesses


def main():
    header, rows = load(sys.argv[1])
    guesses = build(header, rows)
    for n, d in guesses.items():
        print(f"row {n}: " + ", ".join(f"{g}={v:.2f}" for g, v in d.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
