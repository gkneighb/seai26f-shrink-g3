import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = []
    for x in rows:
        data.append([np.nan if v.strip() == "?" or v.strip() == "" else float(v) for v in x])
    return header, np.array(data, dtype=float)


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def score(models, X):
    p = np.column_stack([m.predict_proba(X)[:, list(m.classes_).index(1)]
                         if 1 in m.classes_ else np.zeros(len(X)) for m in models])
    return p.max(axis=1)


def candidates(col, cur, n=15):
    u = np.unique(col)
    if len(u) > n:
        u = np.unique(np.quantile(col, np.linspace(0, 1, n)))
    u = np.unique(np.append(u, 0.0))
    return [v for v in u if v != cur]


def search(models, x, Xtr, imp, scale):
    nf = len(x)
    cands = [candidates(Xtr[:, j], x[j]) for j in range(nf)]
    # single feature
    best = None
    for j in range(nf):
        if not cands[j]:
            continue
        M = np.tile(x, (len(cands[j]), 1))
        M[:, j] = cands[j]
        s = score(models, M)
        for v, sc in zip(cands[j], s):
            if sc < 0.5:
                cost = abs(v - x[j]) / scale[j]
                if best is None or cost < best[0]:
                    best = (cost, {j: v})
    if best:
        return best[1]
    # pairs among top features
    top = list(np.argsort(-imp)[:10])
    for a, b in itertools.combinations(top, 2):
        for va in cands[a]:
            M = np.tile(x, (len(cands[b]), 1))
            M[:, a] = va
            M[:, b] = cands[b]
            if not len(cands[b]):
                continue
            s = score(models, M)
            for vb, sc in zip(cands[b], s):
                if sc < 0.5:
                    cost = abs(va - x[a]) / scale[a] + abs(vb - x[b]) / scale[b]
                    if best is None or cost < best[0]:
                        best = (cost, {a: va, b: vb})
    if best:
        return best[1]
    # greedy
    cur = x.copy()
    changes = {}
    for _ in range(nf):
        base = score(models, cur[None, :])[0]
        bj = None
        for j in range(nf):
            if j in changes or not cands[j]:
                continue
            M = np.tile(cur, (len(cands[j]), 1))
            M[:, j] = cands[j]
            s = score(models, M)
            k = int(np.argmin(s))
            if bj is None or s[k] < bj[0]:
                bj = (s[k], j, cands[j][k])
        if bj is None or bj[0] >= base and changes:
            break
        cur[bj[1]] = bj[2]
        changes[bj[1]] = bj[2]
        if bj[0] < 0.5:
            break
    return changes


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, D = load(path)
    gidx = [header.index(g) for g in GOALS]
    iidx = [i for i, h in enumerate(header) if h not in GOALS and not h.endswith("X")]
    names = [header[i] for i in iidx]
    X = D[:, iidx]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    models = []
    imp = np.zeros(len(iidx))
    for g in gidx:
        y = (D[:, g] == 1).astype(int)
        m = RandomForestClassifier(n_estimators=150, random_state=0, class_weight="balanced",
                                   min_samples_leaf=2, n_jobs=-1)
        m.fit(X, y)
        models.append(m)
        imp += m.feature_importances_
    scale = X.std(axis=0)
    scale = np.where(scale == 0, 1, scale)
    x = X[row].copy()
    actual = {g: D[row, i] for g, i in zip(GOALS, gidx)}
    print(f"Row {row}: current flags {actual}")
    p0 = score(models, x[None, :])[0]
    print(f"Model's max smell probability now: {p0:.2f}")
    if p0 < 0.5 and all(v != 1 for v in actual.values()):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch = search(models, x, X, imp, scale)
    out = {}
    for j, v in ch.items():
        out[names[j]] = fmt(v)
        print(f"Change {names[j]}: {fmt(x[j])} -> {fmt(v)}")
    y = x.copy()
    for j, v in ch.items():
        y[j] = v
    print(f"Predicted max smell probability after change: {score(models, y[None, :])[0]:.2f}")
    if not out:
        print("No change found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
