import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tonum(s):
    try:
        return float(s)
    except Exception:
        return np.nan


def build(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        h = h.strip()
        if h.endswith("X") and h[-1].isupper():
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, 1.0 if h.endswith("-") else -1.0))
        elif h[0].isupper():
            feats.append(i)
    n = len(rows)
    X = np.array([[tonum(r[i]) if i < len(r) else np.nan for i in feats] for r in rows], float).reshape(n, len(feats))
    G = np.array([[tonum(r[i]) if i < len(r) else np.nan for i, _ in goals] for r in rows], float).reshape(n, len(goals))
    sign = np.array([s for _, s in goals])
    for j in range(X.shape[1]):
        c = X[:, j]
        m = np.nanmedian(c) if np.any(~np.isnan(c)) else 0.0
        c[np.isnan(c)] = m
    keep = X.std(axis=0) > 0
    X = X[:, keep]
    X = (X - X.mean(axis=0)) / X.std(axis=0) if X.shape[1] else np.zeros((n, 1))
    return X, G, sign


def score(G, sign, idx):
    # lower is better; normalise by min-max over looked-at rows
    sub = G[idx] * sign
    lo = np.nanmin(sub, axis=0)
    hi = np.nanmax(sub, axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    z = (sub - lo) / span
    return np.nanmean(z, axis=1)


def run(path, subset=None):
    from sklearn.ensemble import ExtraTreesRegressor
    header, rows = load(path)
    X, G, sign = build(header, rows)
    n = len(rows)
    cand = list(range(n)) if not subset else [r for r in subset if 0 <= r < n]
    rng = np.random.RandomState(0)
    budget = min(12, len(cand))
    labelled = []
    # initial: farthest-point diversity
    first = cand[int(np.argmin(np.linalg.norm(X[cand] - X[cand].mean(axis=0), axis=1)))]
    labelled.append(first)
    d = np.linalg.norm(X[cand] - X[first], axis=1)
    while len(labelled) < min(5, budget):
        k = cand[int(np.argmax(d))]
        labelled.append(k)
        d = np.minimum(d, np.linalg.norm(X[cand] - X[k], axis=1))
    while len(labelled) < budget:
        y = score(G, sign, labelled)
        y = np.nan_to_num(y, nan=1.0)
        m = ExtraTreesRegressor(n_estimators=100, random_state=0, min_samples_leaf=1)
        m.fit(X[labelled], y)
        rest = [r for r in cand if r not in labelled]
        preds = np.array([t.predict(X[rest]) for t in m.estimators_])
        acq = preds.mean(axis=0) - 0.5 * preds.std(axis=0)
        labelled.append(rest[int(np.argmin(acq))])
    y = np.nan_to_num(score(G, sign, labelled), nan=1.0)
    m = ExtraTreesRegressor(n_estimators=200, random_state=0)
    m.fit(X[labelled], y)
    rest = [r for r in cand if r not in labelled]
    pred = {r: p for r, p in zip(rest, m.predict(X[rest]))} if rest else {}
    actual = {r: s for r, s in zip(labelled, y)}
    allsc = dict(pred)
    allsc.update(actual)
    picks = sorted(allsc, key=lambda r: allsc[r])[:12]
    print("Looked at goals of %d plans; recommended plans for review (best first):" % len(labelled))
    for r in picks:
        tag = "measured" if r in actual else "predicted"
        print("  row %d (%s score %.3f)" % (r, tag, allsc[r]))
    print("RESULT " + json.dumps({"labelled": [int(x) for x in labelled], "picks": [int(x) for x in picks]}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py <csv> [row numbers]")
    sub = [int(a) for a in sys.argv[2:]] or None
    run(sys.argv[1], sub)
