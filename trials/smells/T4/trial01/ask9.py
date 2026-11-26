import sys
import json

from ask1 import load, num
from ask2 import feature_cols, build_matrix


def strange_scores(header, rows):
    import numpy as np
    from sklearn.ensemble import IsolationForest

    feats = feature_cols(header)
    X = np.array(build_matrix(rows, feats), dtype=float)
    keep = [j for j in range(X.shape[1]) if X[:, j].std() > 0]
    X = X[:, keep]
    if X.shape[1] == 0 or len(X) == 0:
        return [0.0] * len(rows)
    # rank-transform to be robust to heavy tails
    R = np.zeros_like(X)
    for j in range(X.shape[1]):
        order = X[:, j].argsort(kind="mergesort")
        r = np.empty(len(X))
        r[order] = np.arange(len(X))
        R[:, j] = r / max(1, len(X) - 1)
    m = IsolationForest(n_estimators=300, random_state=0)
    m.fit(R)
    s1 = -m.score_samples(R)
    # robust z-score magnitude on raw (log) values
    L = np.log1p(np.abs(X)) * np.sign(X)
    med = np.median(L, axis=0)
    mad = np.median(np.abs(L - med), axis=0)
    sd = np.where(mad > 0, mad * 1.4826, L.std(axis=0))
    sd[sd == 0] = 1.0
    z = np.abs((L - med) / sd)
    s2 = np.sort(z, axis=1)[:, -3:].mean(axis=1)

    def rk(v):
        o = v.argsort(kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        return r / max(1, len(v) - 1)

    return list(rk(s1) + rk(s2) + 0.01 * s1)


def main():
    header, rows = load(sys.argv[1])
    scores = strange_scores(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    idx = {h: i for i, h in enumerate(header)}
    print("Five methods least like the rest of the codebase (unsupervised outlier score "
          "over the metric columns; goal columns not used):")
    for i in top:
        r = rows[i]

        def g(n):
            k = idx.get(n)
            return r[k] if k is not None and k < len(r) else "?"
        print(f"  row {i}: score={scores[i]:.3f} LOC={g('LOC_method')} "
              f"CYCLO={g('CYCLO_method')} ATFD={g('ATFD_method')} NOP={g('NOP_method')}")
    print("These are statistical outliers; unusual shape may hint at generated code, "
          "but that needs a manual look.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
