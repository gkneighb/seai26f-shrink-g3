import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def build(header, data):
    inputs, goals = [], []
    for j, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(j)
        else:
            inputs.append(j)
    n = len(data)

    def col(j, numeric):
        out = []
        for r in data:
            v = r[j].strip() if j < len(r) else "?"
            out.append(v)
        if numeric:
            res = []
            for v in out:
                try:
                    res.append(float(v) if v != "?" else np.nan)
                except ValueError:
                    res.append(np.nan)
            return np.array(res)
        cats = {}
        res = []
        for v in out:
            if v == "?":
                res.append(np.nan)
            else:
                res.append(cats.setdefault(v, len(cats)))
        return np.array(res, dtype=float)

    cols = []
    for j in inputs:
        c = col(j, header[j][0].isupper())
        if np.all(np.isnan(c)):
            c = col(j, False)
        med = np.nanmedian(c) if not np.all(np.isnan(c)) else 0.0
        c = np.where(np.isnan(c), med, c)
        if np.std(c) > 0:
            cols.append(c)
    X = np.column_stack(cols) if cols else np.zeros((n, 1))
    Y = np.column_stack([col(j, True) for j in goals]) if goals else np.zeros((n, 0))
    return X, Y, [header[j] for j in goals]


def score(X, Y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    n = len(X)
    total = np.zeros(n)
    k = min(5, n)
    for g in range(Y.shape[1]):
        y = Y[:, g].copy()
        ok = ~np.isnan(y)
        if ok.sum() < 10:
            continue
        if np.all(y[ok] > 0):
            y = np.log(y)
        pred = np.full(n, np.nan)
        idx = np.where(ok)[0]
        for tr, te in KFold(k, shuffle=True, random_state=1).split(idx):
            m = RandomForestRegressor(150, random_state=1, n_jobs=-1, min_samples_leaf=2)
            m.fit(X[idx[tr]], y[idx[tr]])
            pred[idx[te]] = m.predict(X[idx[te]])
        res = y - pred
        res = np.where(np.isnan(res), 0, res)
        med = np.median(res)
        mad = np.median(np.abs(res - med)) * 1.4826 or (np.std(res) or 1.0)
        z = (res - med) / mad
        total += z ** 2
    return np.sqrt(total)


def main():
    header, data = load(sys.argv[1])
    X, Y, gnames = build(header, data)
    s = score(X, Y)
    cand = list(range(len(data)))
    if len(sys.argv) > 2:
        try:
            sub = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(data)]
            if sub:
                cand = sub
        except ValueError:
            pass
    order = sorted(cand, key=lambda i: -s[i])[:5]
    print("Rows whose goal values (%s) fit their inputs worst:" % ", ".join(gnames))
    for i in order:
        print("row %d: strangeness %.2f" % (i, s[i]))
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
