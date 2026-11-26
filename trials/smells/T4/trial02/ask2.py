import json
import sys

import numpy as np

from ask1 import load, to_num

GOALS = ["Is_LM+", "Is_FE+"]


def build(path):
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h in GOALS]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]

    def cell(r, i):
        return to_num(r[i]) if i < len(r) else float("nan")

    X = np.nan_to_num(np.array([[cell(r, i) for i in feat_idx] for r in rows],
                               dtype=float), nan=0.0)
    G = np.array([[cell(r, i) for i in goal_idx] for r in rows], dtype=float)
    return header, goal_idx, X, G


def guess(path, extra=None):
    from sklearn.ensemble import RandomForestClassifier
    header, goal_idx, X, G = build(path)
    names = [header[i] for i in goal_idx]
    n = len(X)
    unknown = [i for i in range(n) if np.all(np.isnan(G[i]))]
    targets = sorted(set(unknown) | {i for i in (extra or []) if 0 <= i < n})
    guesses = {str(i): {} for i in targets}
    if not targets:
        return names, guesses, unknown
    for j, name in enumerate(names):
        known = ~np.isnan(G[:, j])
        y = (G[known, j] > 0).astype(int)
        if known.sum() == 0:
            p = np.zeros(len(targets))
        elif len(set(y)) < 2:
            p = np.full(len(targets), float(y[0]))
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                         n_jobs=-1, class_weight="balanced")
            clf.fit(X[known], y)
            p = clf.predict_proba(X[targets])[:, 1]
        for t, v in zip(targets, p):
            guesses[str(t)][name] = round(float(v), 4)
    return names, guesses, unknown


def describe(g):
    lm = g.get("Is_LM+", 0) >= 0.5
    fe = g.get("Is_FE+", 0) >= 0.5
    if lm and fe:
        return "both long method and feature envy"
    if lm:
        return "long method"
    if fe:
        return "feature envy"
    return "neither"


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    extra = None
    if len(sys.argv) > 2:
        try:
            extra = [int(a) for a in sys.argv[2:]]
        except ValueError:
            extra = None
    names, guesses, unknown = guess(sys.argv[1], extra)
    if not guesses:
        print("No rows with unknown goals to guess.")
    for r, g in guesses.items():
        print(f"row {r}: probability " +
              ", ".join(f"{k}={v:.2f}" for k, v in g.items()) +
              f" -> guess: {describe(g)}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
