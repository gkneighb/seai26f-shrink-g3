import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def build(header, rows):
    gi = [i for i, h in enumerate(header) if h.endswith("-")][0]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [i for i in range(len(header)) if i != gi and i not in ignore]
    X = np.array([[to_float(r[i]) for i in feat] for r in rows], dtype=float)
    y = np.array([to_float(r[gi]) for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Xs = (X - X.mean(axis=0)) / sd
    return Xs, y, header[gi]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y_hidden, gname = build(header, rows)
    n = len(X)
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor

    labelled = []
    obs = {}

    def look(i):
        if i in obs:
            return
        labelled.append(i)
        obs[i] = y_hidden[i]

    k = min(5, n)
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(X)
    for c in km.cluster_centers_:
        d = np.linalg.norm(X - c, axis=1)
        for i in np.argsort(d):
            if int(i) not in obs:
                look(int(i))
                break

    budget = min(10, n)
    while len(labelled) < budget:
        good = [i for i in labelled if not np.isnan(obs[i])]
        cand = np.array([i for i in range(n) if i not in obs])
        if len(cand) == 0:
            break
        if len(good) < 3:
            look(int(cand[0]))
            continue
        rf = RandomForestRegressor(n_estimators=200, random_state=0)
        rf.fit(X[good], [obs[i] for i in good])
        preds = np.array([t.predict(X[cand]) for t in rf.estimators_])
        score = preds.mean(0) - 0.5 * preds.std(0)
        look(int(cand[np.argmin(score)]))

    good = [i for i in labelled if not np.isnan(obs[i])]
    score = {}
    if len(good) >= 3:
        rf = RandomForestRegressor(n_estimators=300, random_state=0)
        rf.fit(X[good], [obs[i] for i in good])
        p = rf.predict(X)
        for i in range(n):
            score[i] = p[i]
    else:
        for i in range(n):
            score[i] = 0.0
    for i in good:
        score[i] = obs[i]
    for i in labelled:
        if np.isnan(obs[i]):
            score[i] = np.inf
    picks = sorted(range(n), key=lambda i: score[i])[:12]

    print("Looked at %d rows; recommended runs (lowest expected %s first):" % (len(labelled), gname))
    for i in picks:
        tag = "measured" if i in obs else "predicted"
        print("row %d: %s %.4g" % (i, tag, score[i]))
    print("RESULT " + json.dumps({"labelled": [int(i) for i in labelled],
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
