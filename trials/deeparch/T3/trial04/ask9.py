import sys
import json
import csv


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def build(header, data):
    import numpy as np
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    gi = goal_idx[0]
    feats = [i for i in range(len(header)) if i != gi and i not in ignore and i not in goal_idx]
    n = len(data)
    y = np.full(n, np.nan)
    for r, row in enumerate(data):
        try:
            y[r] = float(row[gi]) if row[gi].strip() != "?" else np.nan
        except (ValueError, IndexError):
            pass
    cols = []
    for i in feats:
        vals = [(row[i].strip() if i < len(row) else "?") for row in data]
        numeric = True
        parsed = []
        for v in vals:
            if v == "?":
                parsed.append(np.nan)
                continue
            try:
                parsed.append(float(v))
            except ValueError:
                numeric = False
                break
        if numeric:
            a = np.array(parsed, dtype=float)
            med = np.nanmedian(a) if not np.all(np.isnan(a)) else 0.0
            miss = np.isnan(a)
            a[miss] = med
            cols.append(a)
            if miss.any():
                cols.append(miss.astype(float))
        else:
            cats = {}
            a = np.array([cats.setdefault(v, len(cats)) for v in vals], dtype=float)
            cols.append(a)
    X = np.column_stack(cols) if cols else np.zeros((n, 1))
    return X, y


def scores(X, y):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    ok = ~np.isnan(y)
    idx = np.where(ok)[0]
    Xs, ys = X[idx], y[idx]
    pred = np.zeros(len(idx))
    reps = 3
    for seed in range(reps):
        kf = KFold(n_splits=10, shuffle=True, random_state=seed)
        for tr, te in kf.split(Xs):
            m = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                      random_state=seed, n_jobs=-1)
            m.fit(Xs[tr], ys[tr])
            pred[te] += m.predict(Xs[te]) / reps
    res = ys - pred
    scale = np.median(np.abs(res - np.median(res))) * 1.4826 or (np.std(res) or 1.0)
    z = np.abs(res - np.median(res)) / scale
    out = np.zeros(len(y))
    out[idx] = z
    return out, pred, idx


def main():
    import numpy as np
    path = sys.argv[1]
    header, data = load(path)
    X, y = build(header, data)
    z, pred, idx = scores(X, y)
    order = sorted(idx, key=lambda r: -z[r])
    top = [int(r) for r in order[:5]]
    pmap = {int(r): p for r, p in zip(idx, pred)}
    print("Rows whose bill is most inconsistent with their settings "
          "(out-of-fold random forest residual, robust z-score):")
    for r in top:
        print(f"row {r}: actual {y[r]:.4g}, expected {pmap[r]:.4g}, score {z[r]:.2f}")
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for r in extra:
        if 0 <= r < len(y) and not np.isnan(y[r]):
            print(f"requested row {r}: actual {y[r]:.4g}, expected {pmap[r]:.4g}, score {z[r]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
