import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load

GOAL = "Aws-theano-"


def parse_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def build_features(header, rows, feat_idx):
    cols = []
    for j in feat_idx:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        parsed = [parse_float(v) for v in raw]
        non_missing = [v for v, p in zip(raw, parsed) if v not in ("?", "")]
        numeric = all(p is not None for v, p in zip(raw, parsed) if v not in ("?", ""))
        if numeric:
            vals = [p for p in parsed if p is not None]
            fill = float(np.median(vals)) if vals else 0.0
            col = [fill if p is None else p for p in parsed]
        else:
            cats = {c: k for k, c in enumerate(sorted(set(non_missing)))}
            col = [float(cats.get(v, -1)) for v in raw]
        cols.append(col)
    return np.array(cols, dtype=float).T if cols else np.zeros((len(rows), 0))


def guess(path, requested=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)

    ys = {}
    missing = []
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if len(r) > gi else None
        if v is None:
            missing.append(i)
        else:
            ys[i] = v

    targets = list(requested) if requested else missing
    targets = [t for t in targets if 0 <= t < len(rows)]
    train = [i for i in ys if i not in set(targets)]
    out = {}
    if not train:
        for t in targets:
            out[str(t)] = {GOAL: 0.0}
        return out
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(X[train], np.array([ys[i] for i in train]))
    if targets:
        preds = model.predict(X[targets])
        for t, p in zip(targets, preds):
            out[str(t)] = {GOAL: float(p)}
    return out


def main():
    path = sys.argv[1]
    requested = []
    for a in sys.argv[2:]:
        try:
            requested.append(int(a))
        except ValueError:
            pass
    guesses = guess(path, requested)
    if guesses:
        print("Estimated training bill for each config to be launched:")
        for k, v in guesses.items():
            print(f"  row {k}: about {v[GOAL]:.4g}")
    else:
        print("No rows need a guess.")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
