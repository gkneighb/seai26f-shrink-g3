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


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore
             and header[i][:1].isupper()]
    cats = {}
    X = np.zeros((len(rows), len(feats)))
    for r, row in enumerate(rows):
        for c, j in enumerate(feats):
            v = row[j].strip() if j < len(row) else "?"
            if v == "?" or v == "":
                X[r, c] = np.nan
                continue
            lv = v.lower()
            if lv in ("true", "false"):
                X[r, c] = 1.0 if lv == "true" else 0.0
                continue
            try:
                X[r, c] = float(v)
            except ValueError:
                d = cats.setdefault(c, {})
                X[r, c] = d.setdefault(v, len(d))
    X = np.nan_to_num(X, nan=0.0)
    y = np.zeros(len(rows))
    for r, row in enumerate(rows):
        s = 0.0
        for j in goals:
            try:
                val = float(row[j])
            except (ValueError, IndexError):
                val = 0.0
            s += val if header[j].endswith("+") else -val
        y[r] = s
    return X, y


def stream(X, y, warm=20, refit=10):
    from sklearn.ensemble import RandomForestRegressor
    flagged = []
    model = None
    thr = None
    last_fit = 0
    n = len(y)
    for i in range(n):
        if i >= warm and (model is None or i - last_fit >= refit):
            model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                          oob_score=True, bootstrap=True,
                                          random_state=0, n_jobs=-1)
            model.fit(X[:i], y[:i])
            oob = np.asarray(model.oob_prediction_)
            thr = float(np.percentile(oob, 75))
            last_fit = i
        if model is not None:
            p = float(model.predict(X[i:i + 1])[0])
            if p > 0 and p >= thr:
                # cap flagged share to roughly a quarter of arrivals
                if len(flagged) < 0.3 * (i + 1):
                    flagged.append(i)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    flagged = stream(X, y)
    if flagged:
        hit = y[flagged].mean()
    else:
        hit = 0.0
    print(f"Rows: {len(rows)}; flagged {len(flagged)} as they arrived "
          f"(mean smell score of flagged {hit:.2f} vs overall {y.mean():.2f}).")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
