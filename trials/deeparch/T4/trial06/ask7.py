import json
import sys

import numpy as np

from ask1 import load, to_float

BUDGET = 12
N_INIT = 6


def features(header, rows):
    gi = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != gi and j not in ignore]
    X = np.array([[np.nan if (j >= len(r) or to_float(r[j]) is None)
                   else to_float(r[j]) for j in feat] for r in rows], dtype=float)
    for k in range(X.shape[1]):
        col = X[:, k]
        ok = ~np.isnan(col)
        col[~ok] = np.median(col[ok]) if ok.any() else 0.0
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return gi, Z


def pick_initial(Z, cand, k):
    from sklearn.cluster import KMeans
    sub = Z[cand]
    k = min(k, len(cand))
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(sub)
    chosen = []
    for c in range(k):
        d = np.linalg.norm(sub - km.cluster_centers_[c], axis=1)
        for o in np.argsort(d):
            if cand[o] not in chosen:
                chosen.append(cand[o])
                break
    return chosen


def fit_predict(Z, lab, ys, targets):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1,
                              n_jobs=1)
    m.fit(Z[lab], np.array(ys, dtype=float))
    per = np.array([t.predict(Z[targets]) for t in m.estimators_])
    return per.mean(axis=0), per.std(axis=0)


def run(path, subset=None):
    header, rows = load(path)
    gi, Z = features(header, rows)
    n = len(rows)
    cand = [i for i in range(n) if subset is None or i in subset]
    if not cand:
        print("No rows available.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        g = to_float(r[gi]) if gi < len(r) else None
        if g is not None:
            known[i] = g

    for i in pick_initial(Z, cand, N_INIT):
        look(i)

    while len(labelled) < min(BUDGET, len(cand)):
        lab = list(known.keys())
        rest = [i for i in cand if i not in labelled]
        if not rest:
            break
        if len(lab) < 3:
            look(rest[0])
            continue
        mu, sd = fit_predict(Z, lab, [known[i] for i in lab], rest)
        score = mu - 0.5 * sd
        look(rest[int(np.argmin(score))])

    lab = list(known.keys())
    est = dict(known)
    rest = [i for i in cand if i not in known and i not in labelled]
    if rest and len(lab) >= 3:
        mu, _ = fit_predict(Z, lab, [known[i] for i in lab], rest)
        for i, p in zip(rest, mu):
            est[i] = float(p)
    elif rest:
        for i in rest:
            est[i] = float("inf")
    ranked = sorted(est, key=lambda i: est[i])
    picks = ranked[:BUDGET]

    print(f"Looked at the bill of {len(labelled)} rows (budget {BUDGET}): "
          + ", ".join(map(str, labelled)))
    print("Method: spread-out initial sample (k-means), then random-forest guided "
          "choice of the next rows to measure; final picks ranked by measured bill "
          "or forest estimate (lower is better).")
    print("Recommended twelve runs, best first:")
    for i in picks:
        tag = "measured" if i in known else "estimated"
        print(f"  row {i}: {tag} bill {est[i]:.4g}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
