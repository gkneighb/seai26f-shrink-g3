import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def isnum(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def build_features(header, data, feat_idx):
    cols = []
    for j in feat_idx:
        vals = [r[j] for r in data]
        known = [v for v in vals if v != "?"]
        if all(isnum(v) for v in known):
            nums = [float(v) for v in known]
            med = float(np.median(nums)) if nums else 0.0
            cols.append([float(v) if v != "?" else med for v in vals])
        else:
            cats = sorted(set(known))
            if len(cats) > 20:
                continue
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in vals])
    if not cols:
        return np.zeros((len(data), 1))
    return np.array(cols).T


def main(path, wanted):
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h and h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h and not h.endswith("X")]
    X = build_features(header, data, feats)

    def all_missing(r):
        return all(r[g] == "?" for g in goals)

    if wanted:
        targets = [i for i in wanted if 0 <= i < len(data)]
    else:
        targets = [i for i, r in enumerate(data) if all_missing(r)]

    guesses = {}
    for t in targets:
        guesses[str(t)] = {}
    for g in goals:
        tr = [i for i, r in enumerate(data)
              if r[g] != "?" and isnum(r[g]) and i not in set(targets)]
        if not tr:
            tr = [i for i, r in enumerate(data) if r[g] != "?" and isnum(r[g])]
        if not tr:
            for t in targets:
                guesses[str(t)][header[g]] = 0.0
            continue
        y = np.array([float(data[i][g]) for i in tr])
        model = RandomForestRegressor(n_estimators=300, random_state=1,
                                      min_samples_leaf=1, n_jobs=1)
        model.fit(X[tr], y)
        if targets:
            pred = model.predict(X[targets])
            for t, p in zip(targets, pred):
                guesses[str(t)][header[g]] = float(p)

    print("Predicted effort, months, defects and risk for uncosted plans "
          "(random forest trained on rows with known goals):")
    for t in targets:
        parts = ", ".join(f"{k}={v:.2f}" for k, v in guesses[str(t)].items())
        print(f"row {t}: {parts}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    rows = []
    for a in sys.argv[2:]:
        try:
            rows.append(int(a))
        except ValueError:
            pass
    main(sys.argv[1], rows)
