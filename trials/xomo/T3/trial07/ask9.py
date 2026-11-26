import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def analyse(path, only=None):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    header, rows = load(path)
    n = len(rows)
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h[0].isupper():
            inputs.append(i)
    def col(i):
        return np.array([to_float(r[i]) if i < len(r) else np.nan for r in rows])
    X = np.column_stack([col(i) for i in inputs])
    keep = [j for j in range(X.shape[1]) if not np.all(np.isnan(X[:, j]))]
    X = X[:, keep]
    med = np.nanmedian(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    total = np.zeros(n)
    for g in goals:
        y = col(g)
        ok = ~np.isnan(y)
        if ok.sum() < 10:
            continue
        y = np.where(ok, y, np.nanmedian(y))
        ly = np.log1p(np.maximum(y, 0))
        pred = np.zeros(n)
        kf = KFold(5, shuffle=True, random_state=1)
        for tr, te in kf.split(X):
            m = RandomForestRegressor(100, random_state=1, n_jobs=1, min_samples_leaf=2)
            m.fit(X[tr], ly[tr])
            pred[te] = m.predict(X[te])
        res = ly - pred
        med_r = np.median(res)
        mad = np.median(np.abs(res - med_r)) * 1.4826 + 1e-9
        z = (res - med_r) / mad
        total += np.where(ok, z ** 2, 0)
    score = np.sqrt(total)
    cand = list(range(n)) if not only else [r for r in only if 0 <= r < n]
    order = sorted(cand, key=lambda r: -score[r])
    return order[:5], score, header


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()] or None
    top, score, header = analyse(path, only)
    print("Plans whose goal values (effort, months, defects, risks) fit their inputs worst")
    print("(score = combined out-of-fold prediction error; higher = stranger):")
    for r in top:
        print(f"  row {r}: score {score[r]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
