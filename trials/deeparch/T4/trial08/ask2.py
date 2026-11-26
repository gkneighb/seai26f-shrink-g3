import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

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
        nums = [parse_float(v) for v in raw]
        if all(n is not None or v in ("?", "") for n, v in zip(nums, raw)):
            col = np.array([np.nan if n is None else n for n in nums], dtype=float)
        else:
            cats = sorted({v for v in raw if v not in ("?", "")})
            m = {c: float(k) for k, c in enumerate(cats)}
            col = np.array([m.get(v, np.nan) for v in raw], dtype=float)
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        col = np.where(np.isnan(col), med, col)
        cols.append(col)
    return np.column_stack(cols) if cols else np.zeros((len(rows), 0))


def guess(path, wanted=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    y = []
    known = []
    unknown = []
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if gi < len(r) else None
        if v is None:
            unknown.append(i)
        else:
            known.append(i)
            y.append(v)
    targets = unknown if wanted is None else wanted
    out = {}
    if not targets:
        return out
    if not known:
        return {i: {GOAL: 0.0} for i in targets}
    y = np.array(y)
    Xk = X[known]
    Xt = X[targets]
    rf = RandomForestRegressor(n_estimators=300, random_state=0).fit(Xk, y)
    pred = rf.predict(Xt)
    if len(known) >= 20:
        gb = GradientBoostingRegressor(random_state=0).fit(Xk, y)
        pred = 0.5 * pred + 0.5 * gb.predict(Xt)
    for i, p in zip(targets, pred):
        out[i] = {GOAL: float(p)}
    return out


def main():
    path = sys.argv[1]
    wanted = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    res = guess(path, wanted)
    print("Estimated training bill (Aws-theano-) for each requested config:")
    for i, d in res.items():
        print(f"row {i}: estimated bill {d[GOAL]:.4f}")
    print("RESULT " + json.dumps({"guesses": {str(i): d for i, d in res.items()}}))


if __name__ == "__main__":
    main()
