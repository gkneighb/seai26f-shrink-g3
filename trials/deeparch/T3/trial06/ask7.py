import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    goal_idx = None
    feat_idx = []
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if goal_idx is None:
                goal_idx = j
            continue
        feat_idx.append(j)
    cols = []
    for j in feat_idx:
        raw = [row[j].strip() if j < len(row) else "?" for row in rows]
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
        col = np.array(vals, dtype=float)
        if np.all(np.isnan(col)):
            col = np.zeros(len(rows))
        col[np.isnan(col)] = np.nanmedian(col)
        cols.append(col)
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    sd = X.std(0)
    sd[sd == 0] = 1
    X = (X - X.mean(0)) / sd
    return X, goal_idx


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, gi = build(header, rows)
    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        sub = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sub = [i for i in sub if 0 <= i < n]
        if sub:
            cand = sub
    sign = 1.0
    if header[gi].endswith("+"):
        sign = -1.0

    labelled = []
    y = {}

    def reveal(i):
        labelled.append(i)
        try:
            v = float(rows[i][gi])
            if np.isfinite(v):
                y[i] = sign * v
        except (ValueError, IndexError):
            pass

    rng = np.random.RandomState(0)
    budget = 12
    # initial diverse points via farthest-point sampling
    first = cand[rng.randint(len(cand))]
    chosen = [first]
    d = np.linalg.norm(X[cand] - X[first], axis=1)
    while len(chosen) < min(5, len(cand)):
        k = cand[int(np.argmax(d))]
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(X[cand] - X[k], axis=1))
    for i in chosen:
        reveal(i)

    from sklearn.ensemble import RandomForestRegressor

    def fit():
        idx = list(y.keys())
        if len(idx) < 2:
            return None
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        m.fit(X[idx], [y[i] for i in idx])
        return m

    def predict(m, idx):
        preds = np.array([t.predict(X[idx]) for t in m.estimators_])
        return preds.mean(0), preds.std(0)

    while len(labelled) < min(budget, len(cand)):
        m = fit()
        rest = [i for i in cand if i not in labelled]
        if not rest:
            break
        if m is None:
            reveal(rest[rng.randint(len(rest))])
            continue
        mu, sd = predict(m, rest)
        score = mu - 1.0 * sd
        reveal(rest[int(np.argmin(score))])

    m = fit()
    scores = {}
    for i in y:
        scores[i] = y[i]
    rest = [i for i in cand if i not in labelled]
    if m is not None and rest:
        mu, _ = predict(m, rest)
        for i, v in zip(rest, mu):
            scores[i] = v
    picks = sorted(scores, key=lambda i: scores[i])[:12]

    print("Recommended runs (row numbers, best first), with goal %s:" % header[gi])
    for i in picks:
        tag = "measured" if i in y else "predicted"
        print("row %d: %.4f (%s)" % (i, sign * scores[i], tag))
    if y:
        b = min(y, key=lambda i: y[i])
        print("Cheapest measured so far: row %d at %.4f" % (b, sign * y[b]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
