import sys
import json

from ask1 import load, num


def strange(header, rows, k=5):
    import numpy as np
    from sklearn.ensemble import IsolationForest

    goals = [h for h in header if h.endswith("+")]
    cols = [i for i, h in enumerate(header)
            if h not in goals and h[:1].isupper() and not h.endswith("X")]
    X = []
    for r in rows:
        out = []
        for i in cols:
            v = num(r[i]) if i < len(r) and r[i] != "?" else None
            out.append(np.nan if v is None else v)
        X.append(out)
    X = np.array(X, dtype=float)
    if X.size == 0:
        return [], []
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    # robust scaling
    q1 = np.quantile(X, 0.25, axis=0)
    q3 = np.quantile(X, 0.75, axis=0)
    sc = q3 - q1
    sd = X.std(axis=0)
    sc = np.where(sc > 0, sc, np.where(sd > 0, sd, 1.0))
    Z = (X - med) / sc
    Z = np.clip(Z, -50, 50)
    m = IsolationForest(n_estimators=300, random_state=0, n_jobs=1)
    m.fit(Z)
    s = -m.score_samples(Z)
    order = sorted(range(len(rows)), key=lambda i: (-s[i], i))
    return order[:k], s


def main():
    header, rows = load(sys.argv[1])
    top, s = strange(header, rows)
    print("Methods that look least like the rest of the codebase "
          "(isolation-forest outlier score over the metrics, goals ignored):")
    for i in top:
        print(f"row {i}: strangeness={s[i]:.3f}")
    print("Unusual metric profiles can hint at generated code, but this "
          "only shows they are atypical, not that they are generated.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
