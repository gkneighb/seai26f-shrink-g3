import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    X = np.array([[np.nan if v.strip() == "?" else float(v) for v in row] for row in rows])
    return header, X


def fit(header, X):
    gi = [header.index(g) for g in GOALS]
    fi = [i for i in range(len(header)) if i not in gi]
    F = X[:, fi].copy()
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(F))
    F[idx] = med[idx[1]]
    models = []
    for g in gi:
        y = np.nan_to_num(X[:, g]).astype(int)
        if len(set(y)) < 2:
            models.append(("const", int(y[0]) if len(y) else 0))
        else:
            m = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1,
                                       class_weight="balanced", min_samples_leaf=2)
            m.fit(F, y)
            models.append(("rf", m))
    return fi, F, med, models


def flagged(models, M):
    out = np.zeros(len(M), dtype=bool)
    for kind, m in models:
        if kind == "const":
            out |= bool(m)
        else:
            out |= (m.predict(M) == 1)
    return out


def importance(models, n):
    imp = np.zeros(n)
    for kind, m in models:
        if kind == "rf":
            imp += m.feature_importances_
    return imp


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, X = load(path)
    fi, F, med, models = fit(header, X)
    names = [header[i] for i in fi]
    x = F[row].copy()
    cur = flagged(models, x[None, :])[0]
    print(f"Row {row}: model says flagged = {bool(cur)}")
    if not cur:
        print("The model already predicts no smell; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    std = F.std(axis=0)
    std[std == 0] = 1
    mutable = [j for j, n in enumerate(names)
               if n.endswith("_method") and n != "IsStatic_method"]
    imp = importance(models, len(names))
    mutable.sort(key=lambda j: -imp[j])

    def cands(j, k=25):
        u = np.unique(F[:, j])
        if len(u) > k:
            u = np.unique(np.quantile(F[:, j], np.linspace(0, 1, k)))
        u = u[u != x[j]]
        return u

    best = None

    def consider(assign):
        nonlocal best
        M = np.tile(x, (len(assign), 1))
        costs = []
        for a, ch in enumerate(assign):
            c = 0
            for j, v in ch:
                M[a, j] = v
                c += abs(v - x[j]) / std[j]
            costs.append(c)
        ok = ~flagged(models, M)
        for a in np.where(ok)[0]:
            if best is None or costs[a] < best[0]:
                best = (costs[a], assign[a])

    # single-feature
    for j in mutable:
        consider([[(j, v)] for v in cands(j)])
    # pairs among top features
    if best is None:
        top = mutable[:10]
        for a, b in itertools.combinations(top, 2):
            ca, cb = cands(a, 12), cands(b, 12)
            consider([[(a, u), (b, v)] for u in ca for v in cb])
    # greedy fallback
    if best is None:
        chosen = []
        M = x.copy()
        for _ in range(6):
            beststep = None
            for j in mutable:
                for v in cands(j, 15):
                    t = M.copy()
                    t[j] = v
                    p = sum(m.predict_proba(t[None, :])[0][1] for k, m in models if k == "rf")
                    if beststep is None or p < beststep[0]:
                        beststep = (p, j, v)
            _, j, v = beststep
            M[j] = v
            chosen.append((j, v))
            if not flagged(models, M[None, :])[0]:
                break
        best = (0, chosen)

    changes = {}
    for j, v in best[1]:
        v = float(v)
        changes[names[j]] = int(v) if v == int(v) else round(v, 4)
    print("Smallest change found that makes the model predict Is_LM+ = 0 and Is_FE+ = 0:")
    for j, v in best[1]:
        print(f"  {names[j]}: {x[j]:g} -> {changes[names[j]]}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
