import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def parse_columns(header, data):
    feats, goals = {}, {}
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        raw = [(r[j].strip() if j < len(r) else "?") for r in data]
        isnum = name[0].isupper()
        goal = name.endswith("+") or name.endswith("-")
        if isnum:
            vals = np.array([np.nan if v == "?" else float(v) for v in raw])
        else:
            cats = {}
            vals = np.array([np.nan if v == "?" else cats.setdefault(v, len(cats)) for v in raw], dtype=float)
        (goals if goal else feats)[name] = vals
    return feats, goals


def fill(v):
    v = v.copy()
    m = np.nanmedian(v) if not np.all(np.isnan(v)) else 0.0
    v[np.isnan(v)] = m
    return v


def analyse(path, only=None):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold, cross_val_predict

    header, data = load(path)
    feats, goals = parse_columns(header, data)
    X = np.column_stack([fill(v) for v in feats.values()])
    n = X.shape[0]
    score = np.zeros(n)
    per_goal = {}
    for name, y in goals.items():
        mask = ~np.isnan(y)
        yy = fill(y)
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=0, n_jobs=-1)
        pred = cross_val_predict(model, X, yy, cv=KFold(5, shuffle=True, random_state=0))
        res = yy - pred
        res[~mask] = 0
        mad = np.median(np.abs(res - np.median(res))) * 1.4826
        s = mad if mad > 0 else (res.std() or 1.0)
        z = (res - np.median(res)) / s
        per_goal[name] = z
        score += np.minimum(z ** 2, 1e6)
    cand = list(range(n)) if not only else [i for i in only if 0 <= i < n]
    order = sorted(cand, key=lambda i: -score[i])
    return order, score, per_goal, goals


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    order, score, per_goal, goals = analyse(path, only)
    top = order[:5]
    print("Rows whose goal values (effort, months, defects, risks) fit worst with what the plan inputs predict:")
    for i in top:
        detail = ", ".join(f"{k}: z={per_goal[k][i]:.1f}" for k in goals)
        print(f"  row {i}: score {score[i]:.1f} ({detail})")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
