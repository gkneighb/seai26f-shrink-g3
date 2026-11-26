import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = np.full((len(rows), len(header)), np.nan)
    for i, row in enumerate(rows):
        for j, v in enumerate(row[:len(header)]):
            v = v.strip()
            if v == "?" or v == "":
                continue
            try:
                data[i, j] = float(v)
            except ValueError:
                pass
    return header, data


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def probs(models, X):
    return np.column_stack([m.predict_proba(X)[:, list(m.classes_).index(1)]
                            if 1 in m.classes_ else np.zeros(len(X))
                            for m in models])


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    gidx = [header.index(g) for g in GOALS]
    ignore = [j for j, h in enumerate(header)
              if h.endswith("X") or h in GOALS]
    fidx = [j for j in range(len(header)) if j not in ignore]
    names = [header[j] for j in fidx]

    X = data[:, fidx]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    Y = np.nan_to_num(data[:, gidx]).astype(int)

    models = []
    for k in range(len(gidx)):
        m = RandomForestClassifier(n_estimators=150, random_state=0,
                                   class_weight="balanced", min_samples_leaf=2,
                                   n_jobs=1)
        m.fit(X, Y[:, k])
        models.append(m)

    x0 = X[row].copy()
    std = X.std(axis=0)
    std[std == 0] = 1.0
    p0 = probs(models, x0[None, :])[0]
    print(f"Row {row}: Is_LM+={Y[row,0]}, Is_FE+={Y[row,1]}; "
          f"model P(LM)={p0[0]:.2f}, P(FE)={p0[1]:.2f}")

    if Y[row].sum() == 0 and p0.max() < 0.5:
        print("Method is already un-flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 40:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 41)))
            u = np.unique(np.concatenate([u, [0]]))
        u = u[u != x0[j]]
        cands.append(u)

    def ok(p):
        return p.max() < 0.5

    # single-feature search
    best = None
    for j in range(X.shape[1]):
        if len(cands[j]) == 0:
            continue
        M = np.tile(x0, (len(cands[j]), 1))
        M[:, j] = cands[j]
        P = probs(models, M)
        for v, p in zip(cands[j], P):
            if ok(p):
                c = abs(v - x0[j]) / std[j]
                if best is None or c < best[0]:
                    best = (c, {j: v})
    changes = None
    if best:
        changes = best[1]
    else:
        # greedy multi-feature
        cur = x0.copy()
        changes = {}
        for _ in range(8):
            cp = probs(models, cur[None, :])[0]
            if ok(cp):
                break
            bs = None
            for j in range(X.shape[1]):
                if len(cands[j]) == 0:
                    continue
                M = np.tile(cur, (len(cands[j]), 1))
                M[:, j] = cands[j]
                P = probs(models, M)
                for v, p in zip(cands[j], P):
                    drop = (cp.sum() - p.sum()) + (cp.max() - p.max())
                    c = abs(v - x0[j]) / std[j] + 0.1
                    s = drop / c
                    if bs is None or s > bs[0]:
                        bs = (s, j, v)
            if bs is None or bs[0] <= 0:
                break
            cur[bs[1]] = bs[2]
            changes[bs[1]] = bs[2]
        # prune unnecessary changes
        for j in list(changes):
            t = cur.copy()
            t[j] = x0[j]
            if ok(probs(models, t[None, :])[0]):
                cur = t
                del changes[j]

    out = {}
    if changes:
        xn = x0.copy()
        for j, v in changes.items():
            xn[j] = v
            out[names[j]] = fmt(v)
            print(f"Change {names[j]}: {fmt(x0[j])} -> {fmt(v)}")
        pn = probs(models, xn[None, :])[0]
        print(f"Predicted after change: P(LM)={pn[0]:.2f}, P(FE)={pn[1]:.2f}")
    else:
        print("No change found that un-flags this method by the model.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
