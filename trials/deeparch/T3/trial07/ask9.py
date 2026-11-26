import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if len(r) > 0]
    return header, data


def build(header, data):
    goal_idx = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i != goal_idx and i not in ignore]
    n = len(data)
    y = np.full(n, np.nan)
    for r, row in enumerate(data):
        try:
            v = row[goal_idx].strip()
            if v != "?" and v != "":
                y[r] = float(v)
        except (ValueError, IndexError):
            pass
    cols = []
    for i in feats:
        raw = [(row[i].strip() if i < len(row) else "?") for row in data]
        vals = np.full(n, np.nan)
        ok = True
        for k, s in enumerate(raw):
            if s == "?" or s == "":
                continue
            try:
                vals[k] = float(s)
            except ValueError:
                ok = False
                break
        if not ok:
            cats = {}
            vals = np.full(n, np.nan)
            for k, s in enumerate(raw):
                if s == "?" or s == "":
                    continue
                vals[k] = cats.setdefault(s, len(cats))
        med = np.nanmedian(vals) if not np.all(np.isnan(vals)) else 0.0
        vals = np.where(np.isnan(vals), med, vals)
        cols.append(vals)
    X = np.column_stack(cols) if cols else np.zeros((n, 1))
    return X, y


def score(X, y):
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
    from sklearn.model_selection import KFold

    ok = ~np.isnan(y)
    idx = np.where(ok)[0]
    Xo, yo = X[idx], y[idx]
    pred = np.zeros(len(idx))
    k = min(10, max(2, len(idx)))
    kf = KFold(n_splits=k, shuffle=True, random_state=0)
    for tr, te in kf.split(Xo):
        ps = []
        m1 = ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1,
                                 min_samples_leaf=2).fit(Xo[tr], yo[tr])
        ps.append(m1.predict(Xo[te]))
        m2 = GradientBoostingRegressor(random_state=0, n_estimators=200,
                                       max_depth=3, learning_rate=0.05,
                                       subsample=0.8).fit(Xo[tr], yo[tr])
        ps.append(m2.predict(Xo[te]))
        pred[te] = np.mean(ps, axis=0)
    resid = yo - pred
    med = np.median(resid)
    mad = np.median(np.abs(resid - med)) * 1.4826 + 1e-12
    z = np.abs(resid - med) / mad
    full = np.zeros(len(y))
    fp = np.full(len(y), np.nan)
    full[idx] = z
    fp[idx] = pred
    return full, fp


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, y = build(header, data)
    z, pred = score(X, y)
    order = np.argsort(-z)
    top = [int(i) for i in order[:5]]
    print("Rows whose bill is most inconsistent with their settings "
          "(out-of-fold model residual, robust z-score):")
    for i in top:
        print(f"row {i}: actual={y[i]:.4g} expected={pred[i]:.4g} z={z[i]:.2f}")
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for i in extra:
        if 0 <= i < len(y):
            print(f"queried row {i}: actual={y[i]:.4g} expected={pred[i]:.4g} z={z[i]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
