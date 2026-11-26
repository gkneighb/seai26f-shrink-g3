import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from ask1 import load, parse


def goal_indices(header):
    return [i for i, h in enumerate(header) if h and h[-1] in "+-" and h[:1].isupper()]


def feature_indices(header, goals):
    return [i for i, h in enumerate(header)
            if i not in goals and not h.endswith("X") and not (h and h[-1] in "+-")]


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return None if v != v else v


def build_features(rows, fidx):
    cols = []
    for c in fidx:
        raw = [r[c] if c < len(r) else "?" for r in rows]
        nums = [to_float(x) for x in raw]
        present = [x for x in raw if x.strip() not in ("?", "")]
        ok = sum(v is not None for v in nums)
        if present and ok >= 0.9 * len(present):
            col = np.array([np.nan if v is None else v for v in nums], dtype=float)
        else:
            cats = {}
            col = np.empty(len(raw))
            for i, x in enumerate(raw):
                x = x.strip()
                if x in ("?", ""):
                    col[i] = np.nan
                else:
                    col[i] = cats.setdefault(x, len(cats))
        med = np.nanmedian(col) if np.any(~np.isnan(col)) else 0.0
        col = np.where(np.isnan(col), med, col)
        cols.append(col)
    if not cols:
        return np.zeros((len(rows), 1))
    return np.column_stack(cols)


def fit_predict(X, y, Xq):
    preds = []
    rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    rf.fit(X, y)
    preds.append(rf.predict(Xq))
    gb = GradientBoostingRegressor(random_state=0)
    gb.fit(X, y)
    preds.append(gb.predict(Xq))
    return np.mean(preds, axis=0)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = build_features(rows, fidx)

    if len(sys.argv) > 2:
        targets = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    targets.append(int(p))
                except ValueError:
                    pass
    else:
        targets = []
        for i, r in enumerate(rows):
            if all((g >= len(r) or r[g].strip() in ("?", "")) for g in goals):
                targets.append(i)

    guesses = {}
    for t in targets:
        guesses[str(t)] = {}

    for g in goals:
        known = parse(rows, g)
        known = [(i, v) for i, v in known if i not in set(targets)] or known
        if not known or not targets:
            continue
        idx = [i for i, _ in known]
        y = np.array([v for _, v in known])
        pred = fit_predict(X[idx], y, X[targets])
        for t, p in zip(targets, pred):
            guesses[str(t)][header[g]] = float(p)
        print(f"Goal {header[g]} (lower is better): trained on {len(idx)} rows")

    for t in targets:
        for name, v in guesses[str(t)].items():
            print(f"Row {t}: guessed {name} = {v:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
