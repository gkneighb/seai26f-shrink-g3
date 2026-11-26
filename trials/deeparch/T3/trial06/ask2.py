import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals


def build_features(rows, feats):
    cols = []
    for j in feats:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        vals = []
        numeric = True
        for v in raw:
            if v == "?":
                vals.append(np.nan)
                continue
            try:
                vals.append(float(v))
            except ValueError:
                numeric = False
                break
        if not numeric:
            cats = {}
            vals = []
            for v in raw:
                if v == "?":
                    vals.append(np.nan)
                else:
                    vals.append(float(cats.setdefault(v, len(cats))))
        arr = np.array(vals, dtype=float)
        if np.isnan(arr).all():
            arr = np.zeros_like(arr)
        else:
            arr[np.isnan(arr)] = np.nanmedian(arr)
        cols.append(arr)
    return np.column_stack(cols) if cols else np.zeros((len(rows), 1))


def tofloat(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    feats, goals = roles(header)
    X = build_features(rows, feats)
    n = len(rows)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < n]
    else:
        targets = [i for i, r in enumerate(rows)
                   if all((r[g].strip() == "?" if g < len(r) else True) for g in goals)]
    tset = set(targets)

    guesses = {str(t): {} for t in targets}
    for g in goals:
        y = [tofloat(r[g]) if g < len(r) else None for r in rows]
        tr = [i for i in range(n) if i not in tset and y[i] is not None and np.isfinite(y[i])]
        if not tr or not targets:
            continue
        Xt = X[tr]
        yt = np.array([y[i] for i in tr])
        preds = []
        rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        rf.fit(Xt, yt)
        preds.append(rf.predict(X[targets]))
        if len(tr) >= 10:
            gb = GradientBoostingRegressor(random_state=0, n_estimators=200,
                                           max_depth=3, learning_rate=0.05, subsample=0.8)
            gb.fit(Xt, yt)
            preds.append(gb.predict(X[targets]))
        p = np.mean(preds, axis=0)
        for t, v in zip(targets, p):
            guesses[str(t)][header[g]] = float(v)

    print("Estimated training bill (%s) per requested config:" % ", ".join(header[g] for g in goals))
    for t in targets:
        for k, v in guesses[str(t)].items():
            print("row %d: %s ~ %.4f" % (t, k, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
