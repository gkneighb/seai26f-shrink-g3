import sys
import json
import csv
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return None


def build(header, rows):
    n = len(rows)
    goal_idx = None
    feats = []
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if goal_idx is None:
                goal_idx = j
            continue
        feats.append(j)
    cols = []
    for j in feats:
        raw = [r[j] if j < len(r) else "?" for r in rows]
        vals = [to_float(v) for v in raw]
        if any(v is None for v in vals):
            cats = {}
            col = []
            for v in raw:
                if v.strip() == "?":
                    col.append(np.nan)
                else:
                    col.append(cats.setdefault(v, len(cats)))
            col = np.array(col, float)
        else:
            col = np.array(vals, float)
        cols.append(col)
    X = np.column_stack(cols) if cols else np.zeros((n, 0))
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else np.nan for r in rows],
                 dtype=object)
    y = np.array([np.nan if v is None else v for v in y], float)
    return X, y


def residual_scores(X, y):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import KFold

    n = len(y)
    ok = np.isfinite(y)
    Xf = X.copy()
    for j in range(Xf.shape[1]):
        c = Xf[:, j]
        m = np.isnan(c)
        if m.any():
            med = np.nanmedian(c) if (~m).any() else 0.0
            c[m] = med
    idx = np.where(ok)[0]
    Xo, yo = Xf[idx], y[idx]
    scores = np.zeros(len(idx))
    k = min(10, len(idx))
    for tgt in (yo, np.log(yo - yo.min() + 1e-9 + 0.01 * (yo.std() + 1e-9))):
        for make in (
            lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                          random_state=0, n_jobs=-1),
            lambda: GradientBoostingRegressor(random_state=0),
        ):
            pred = np.zeros(len(idx))
            for tr, te in KFold(k, shuffle=True, random_state=0).split(Xo):
                m = make().fit(Xo[tr], tgt[tr])
                pred[te] = m.predict(Xo[te])
            r = tgt - pred
            mad = np.median(np.abs(r - np.median(r))) * 1.4826
            if mad < 1e-12:
                mad = r.std() + 1e-12
            scores += np.abs(r - np.median(r)) / mad
    full = np.full(n, -np.inf)
    full[idx] = scores
    return full


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    s = residual_scores(X, y)
    order = [int(i) for i in np.argsort(-s)[:5]]
    print("Rows whose bill is least consistent with their settings "
          "(cross-validated model residuals, strangest first):")
    for i in order:
        print(f"row {i}: bill={y[i]}, anomaly score={s[i]:.2f}")
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
