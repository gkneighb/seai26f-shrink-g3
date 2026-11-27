import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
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
        nums = [to_float(v) for v in raw]
        known = [v for v in raw if v not in ("?", "")]
        if known and all(to_float(v) is not None for v in known):
            vals = [x for x in nums if x is not None]
            med = float(np.median(vals)) if vals else 0.0
            cols.append([med if x is None else x for x in nums])
        else:
            cats = {c: k for k, c in enumerate(sorted(set(known)))}
            cols.append([cats.get(v, -1) for v in raw])
    return np.array(cols, dtype=float).T if cols else np.zeros((len(rows), 0))


def guess(header, rows, targets=None):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    y = [to_float(r[g]) if len(r) > g else None for r in rows]
    if targets is None:
        targets = [i for i, v in enumerate(y) if v is None]
    tset = set(targets)
    train = [i for i, v in enumerate(y) if v is not None and i not in tset]
    if not train:
        train = [i for i, v in enumerate(y) if v is not None]
    out = {}
    if not targets:
        return out
    if not train:
        return {str(i): {GOAL: 0.0} for i in targets}
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    model.fit(X[train], np.array([y[i] for i in train]))
    pred = model.predict(X[targets])
    for i, p in zip(targets, pred):
        out[str(i)] = {GOAL: float(p)}
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    targets = None
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    guesses = guess(header, rows, targets)
    print("Estimated training bill for the config(s) to be launched:")
    for k, v in guesses.items():
        print("row", k, "estimated bill", round(v[GOAL], 4))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
