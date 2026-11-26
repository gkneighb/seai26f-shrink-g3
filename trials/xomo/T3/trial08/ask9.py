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


def build(header, data):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h[0].isupper():
            inputs.append(i)

    def col(i):
        out = []
        for r in data:
            v = r[i].strip() if i < len(r) else "?"
            try:
                out.append(float(v) if v != "?" else np.nan)
            except ValueError:
                out.append(np.nan)
        return np.array(out)

    X = np.column_stack([col(i) for i in inputs])
    Y = np.column_stack([col(i) for i in goals])
    for M in (X, Y):
        med = np.nanmedian(M, axis=0)
        med = np.where(np.isnan(med), 0, med)
        idx = np.where(np.isnan(M))
        M[idx] = med[idx[1]]
    return X, Y, [header[i] for i in goals]


def scores(X, Y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
    n = len(X)
    total = np.zeros(n)
    Xs = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if np.all(y > 0):
            y = np.log(y)
        k = min(10, n)
        rf = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2)
        pred = cross_val_predict(rf, Xs, y, cv=k)
        res = y - pred
        med = np.median(res)
        mad = np.median(np.abs(res - med)) * 1.4826
        if mad == 0:
            mad = res.std() or 1
        z = (res - med) / mad
        total += np.minimum(z ** 2, 1e4)
    # also multivariate outlyingness of inputs+goals
    Z = np.column_stack([Xs, (Y - Y.mean(0)) / np.where(Y.std(0) == 0, 1, Y.std(0))])
    try:
        cov = np.cov(Z.T) + 1e-3 * np.eye(Z.shape[1])
        inv = np.linalg.inv(cov)
        d = Z - np.median(Z, axis=0)
        m = np.einsum("ij,jk,ik->i", d, inv, d)
        total = total / (np.median(total) or 1) + 0.5 * m / (np.median(m) or 1)
    except Exception:
        pass
    return total


def main():
    header, data = load(sys.argv[1])
    X, Y, gn = build(header, data)
    s = scores(X, Y)
    order = list(np.argsort(-s))
    print("Rows whose goals (%s) least fit what their plan inputs predict:" % ", ".join(gn))
    for r in order[:10]:
        print("row %d score %.2f" % (r, s[r]))
    for a in sys.argv[2:]:
        try:
            r = int(a)
            print("row %d score %.2f" % (r, s[r]))
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"strange": [int(r) for r in order[:5]]}))


if __name__ == "__main__":
    main()
