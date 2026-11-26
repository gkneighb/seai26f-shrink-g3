import sys
import json

from ask1 import load, to_float


def build(header, rows):
    import numpy as np

    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]

    def cell(r, i):
        return r[i] if i < len(r) else "?"

    def feat(r):
        return [to_float(cell(r, i)) for i in numeric]

    train, test = [], []
    for k, r in enumerate(rows):
        vals = [str(cell(r, g)).strip() for g in goals]
        if all(v == "?" for v in vals):
            test.append(k)
        elif all(v != "?" for v in vals):
            train.append(k)
    X = np.nan_to_num(np.array([feat(r) for r in rows], dtype=float), nan=0.0)
    G = np.array([[to_float(cell(r, g)) for g in goals] for r in rows], dtype=float)
    return goals, X, G, train, test


def guess(path):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, rows = load(path)
    goals, X, G, train, test = build(header, rows)
    out = {}
    if not test:
        return out, header, goals
    for g_idx, g in enumerate(goals):
        name = header[g]
        p = np.zeros(len(test))
        if train:
            y = (G[train, g_idx] > 0.5).astype(int)
            if y.min() != y.max():
                clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                             class_weight="balanced", n_jobs=-1)
                clf.fit(X[train], y)
                p = clf.predict_proba(X[test])[:, 1]
            else:
                p = np.full(len(test), float(y[0]))
        for t, k in enumerate(test):
            out.setdefault(int(k), {})[name] = float(round(p[t], 4))
    return out, header, goals


def main():
    path = sys.argv[1]
    guesses, header, goals = guess(path)
    print("Estimated probability that each new method has the smell "
          "(Is_LM+ = long method, Is_FE+ = feature envy):")
    for k in sorted(guesses):
        parts = ", ".join(f"{n}={v:.2f}" for n, v in guesses[k].items())
        lm = guesses[k].get("Is_LM+", 0)
        fe = guesses[k].get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {k}: {parts} -> {verdict}")
    print("RESULT " + json.dumps({"guesses": {str(k): v for k, v in guesses.items()}}))


if __name__ == "__main__":
    main()
