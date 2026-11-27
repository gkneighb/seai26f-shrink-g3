import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indexes, to_float


def feature_indexes(header):
    gi = set(goal_indexes(header))
    out = []
    for i, h in enumerate(header):
        if i in gi:
            continue
        if h.endswith("X"):
            continue
        if not h[:1].isupper():
            continue
        out.append(i)
    return out


def parse_rows(args):
    sel = set()
    for a in args:
        for p in a.replace(",", " ").split():
            try:
                sel.add(int(p))
            except ValueError:
                pass
    return sel


def build_matrix(rows, fi):
    X = np.full((len(rows), len(fi)), np.nan)
    for n, r in enumerate(rows):
        for k, i in enumerate(fi):
            if i < len(r):
                v = to_float(r[i])
                if v is not None:
                    X[n, k] = v
    return X


def guess(header, rows, only=None):
    gi = goal_indexes(header)
    fi = feature_indexes(header)
    X = build_matrix(rows, fi)
    Y = np.full((len(rows), len(gi)), np.nan)
    for n, r in enumerate(rows):
        for k, i in enumerate(gi):
            if i < len(r):
                v = to_float(r[i])
                if v is not None:
                    Y[n, k] = v
    missing = [n for n in range(len(rows)) if np.all(np.isnan(Y[n]))]
    if only:
        targets = sorted(n for n in only if 0 <= n < len(rows))
    else:
        targets = missing
    tset = set(targets)
    train = [n for n in range(len(rows))
             if not np.any(np.isnan(Y[n])) and n not in tset]
    med = np.nanmedian(X[train], axis=0) if train else np.zeros(len(fi))
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    result = {}
    if not targets:
        return gi, result
    if train:
        model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
        model.fit(Xf[train], Y[train])
        pred = model.predict(Xf[targets])
    else:
        pred = np.zeros((len(targets), len(gi)))
    for n, p in zip(targets, pred):
        result[n] = {header[i]: float(round(v, 4)) for i, v in zip(gi, p)}
    return gi, result


def main():
    path = sys.argv[1]
    only = parse_rows(sys.argv[2:]) if len(sys.argv) > 2 else None
    header, rows = load(path)
    gi, result = guess(header, rows, only)
    print("Guessed goals for uncosted plans (random forest trained on costed plans):")
    for n, g in result.items():
        print(f"row {n}: " + ", ".join(f"{k}={v:g}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": {str(n): g for n, g in result.items()}}))


if __name__ == "__main__":
    main()
