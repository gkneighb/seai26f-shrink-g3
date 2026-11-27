import sys
import json
import numpy as np
from ask1 import load


def is_missing(v):
    return v is None or v.strip() in ("?", "")


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def build_features(header, rows, feat_idx):
    cols = []
    for i in feat_idx:
        name = header[i]
        raw = [r[i] if i < len(r) else "?" for r in rows]
        if name[0].isupper():
            vals = [None if is_missing(v) else to_float(v) for v in raw]
            known = [v for v in vals if v is not None]
            med = float(np.median(known)) if known else 0.0
            cols.append([med if v is None else v for v in vals])
        else:
            cats = sorted({v for v in raw if not is_missing(v)})
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in raw])
    if not cols:
        return np.zeros((len(rows), 1))
    return np.array(cols, dtype=float).T


def guess(path, targets=None):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goals and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)

    def goal_vals(r, i):
        return to_float(r[i]) if i < len(r) else None

    if targets is None:
        targets = [k for k, r in enumerate(rows)
                   if all(goal_vals(r, i) is None for i in goals)]
    targets = [k for k in targets if 0 <= k < len(rows)]
    tset = set(targets)

    guesses = {str(k): {} for k in targets}
    for i in goals:
        train = [k for k, r in enumerate(rows)
                 if k not in tset and goal_vals(r, i) is not None]
        if not train:
            for k in targets:
                guesses[str(k)][header[i]] = 0.0
            continue
        y = np.array([goal_vals(rows[k], i) for k in train])
        if targets:
            model = RandomForestRegressor(n_estimators=200, random_state=1,
                                          min_samples_leaf=1)
            model.fit(X[train], y)
            pred = model.predict(X[targets])
            for k, p in zip(targets, pred):
                guesses[str(k)][header[i]] = float(round(p, 4))

    print("Guessed goals for unscored plans (random forest trained on costed rows):")
    for k in targets:
        desc = ", ".join(f"{h}={v}" for h, v in guesses[str(k)].items())
        print(f"  row {k}: {desc}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    tg = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    guess(sys.argv[1], tg)
