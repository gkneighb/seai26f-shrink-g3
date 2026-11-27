import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r]
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [idx[h] for h in ("Is_LM+", "Is_FE+") if h in idx]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]
    data = [[num(row[i]) if i < len(row) else 0.0 for i in feats] for row in rows]
    y = []
    for row in rows:
        s = 0.0
        for g in goals:
            s += num(row[g]) if g < len(row) else 0.0
        y.append(s)

    scores = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        X = np.array(data)
        Y = np.array(y)
        if len(set(y)) > 1 and len(rows) > 5:
            m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1,
                                      min_samples_leaf=2)
            m.fit(X, Y)
            pred = m.oob_prediction_ if getattr(m, "oob_prediction_", None) is not None else m.predict(X)
            scores = list(m.predict(X))
    except Exception:
        scores = None

    if scores is None:
        # heuristic: sum of standardized key smell metrics
        cols = list(zip(*data)) if data else []
        scores = [0.0] * len(rows)
        for name in ("LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
                     "MAXNESTING_method", "NOLV_method", "CINT_method", "FANOUT_method"):
            if name in idx and idx[name] in feats:
                c = [d[feats.index(idx[name])] for d in data]
                mx = max(c) or 1.0
                for k, v in enumerate(c):
                    scores[k] += v / mx
    return scores, y


def main():
    header, rows = load(sys.argv[1])
    scores, y = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], -y[i], i))
    top = order[:5]
    print("Smelliest methods (row numbers, best first):")
    for i in top:
        print("row %d: score %.3f, known smell flags sum %.0f" % (i, scores[i], y[i]))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
