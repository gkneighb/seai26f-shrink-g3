import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse_val(s, cats, j):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        d = cats.setdefault(j, {})
        if s not in d:
            d[s] = float(len(d))
        return d[s]


def run(path, subset=None):
    from sklearn.ensemble import ExtraTreesRegressor
    header, rows = load(path)
    goal = None
    for j, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = j
    if goal is None:
        goal = len(header) - 1
    sign = 1.0 if header[goal].endswith("-") else -1.0  # lower is better after sign
    feats = [j for j, h in enumerate(header)
             if j != goal and not h.endswith("X") and not h.endswith("-") and not h.endswith("+")]
    idx = list(range(len(rows)))
    if subset:
        idx = [i for i in subset if 0 <= i < len(rows)]
    cats = {}
    X, y = [], []
    flagged = []
    model = None
    last_fit = 0
    warm = 20
    for i in idx:
        r = rows[i]
        x = [parse_val(r[j], cats, j) if j < len(r) else np.nan for j in feats]
        yv = parse_val(r[goal], {}, goal) if goal < len(r) else np.nan
        n = len(y)
        if n >= warm:
            step = 1 if n < 100 else 5
            if model is None or n - last_fit >= step:
                Xa = np.array(X, float)
                med = np.nanmedian(Xa, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                Xf = np.where(np.isnan(Xa), med, Xa)
                model = (ExtraTreesRegressor(n_estimators=100, random_state=0, n_jobs=-1)
                         .fit(Xf, np.array(y)), med)
                last_fit = n
            m, med = model
            xa = np.array(x, float)
            xa = np.where(np.isnan(xa), med, xa)
            pred = m.predict(xa.reshape(1, -1))[0]
            thr = np.quantile(y, 0.30)
            if pred <= thr:
                flagged.append(i)
        if not np.isnan(yv):
            X.append(x)
            y.append(sign * yv)
    print(f"Processed {len(idx)} configs in arrival order; flagged {len(flagged)} as likely cheap "
          f"(predicted to be in the best quarter by {header[goal]}).")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    run(sys.argv[1], sub)
