import sys, json, csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    data = np.array([[float("nan") if v.strip() in ("?", "") else float(v) for v in r]
                     for r in rows])
    return header, data


def fit(X, y):
    if len(set(y)) < 2:
        return None, int(y[0])
    m = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
    m.fit(X, y)
    return m, None


def flagged(models, X):
    out = np.zeros(len(X), dtype=bool)
    for m, const in models:
        if m is None:
            out |= bool(const)
        else:
            p = m.predict_proba(X)
            cls = list(m.classes_)
            p1 = p[:, cls.index(1)] if 1 in cls else np.zeros(len(X))
            out |= p1 >= 0.5
    return out


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    gidx = [header.index(g) for g in GOALS]
    inputs = [i for i, h in enumerate(header)
              if i not in gidx and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    X = data[:, inputs]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    models = [fit(X, (data[:, g] == 1).astype(int)) for g in gidx]
    names = [header[i] for i in inputs]
    x0 = X[row].copy()
    std = X.std(axis=0)
    std[std == 0] = 1.0

    print(f"Row {row}: Is_LM+={data[row, gidx[0]]}, Is_FE+={data[row, gidx[1]]}")
    if not flagged(models, x0[None])[0]:
        print("Model says this method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    pref = [j for j, n in enumerate(names) if n.endswith("_method")]
    imp = np.zeros(len(names))
    for m, c in models:
        if m is not None:
            imp += m.feature_importances_
    pref_sorted = sorted(pref, key=lambda j: -imp[j])

    def cands(j, k=25):
        u = np.unique(X[:, j])
        if len(u) > k:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, k)))
        u = u[u != x0[j]]
        return u

    best = None
    # single changes
    for pool in (pref_sorted, sorted(range(len(names)), key=lambda j: -imp[j])):
        for j in pool:
            cs = cands(j, 60)
            if len(cs) == 0:
                continue
            Z = np.tile(x0, (len(cs), 1))
            Z[:, j] = cs
            ok = ~flagged(models, Z)
            for v, o in zip(cs, ok):
                if o:
                    cost = abs(v - x0[j]) / std[j]
                    if best is None or cost < best[0]:
                        best = (cost, {j: v})
        if best:
            break
    # pairs
    if best is None:
        for pool in (pref_sorted[:12], sorted(range(len(names)), key=lambda j: -imp[j])[:12]):
            for a in range(len(pool)):
                for b in range(a + 1, len(pool)):
                    ja, jb = pool[a], pool[b]
                    ca, cb = cands(ja, 15), cands(jb, 15)
                    if len(ca) == 0 or len(cb) == 0:
                        continue
                    A, B = np.meshgrid(ca, cb)
                    A, B = A.ravel(), B.ravel()
                    Z = np.tile(x0, (len(A), 1))
                    Z[:, ja] = A
                    Z[:, jb] = B
                    ok = ~flagged(models, Z)
                    for va, vb, o in zip(A, B, ok):
                        if o:
                            cost = abs(va - x0[ja]) / std[ja] + abs(vb - x0[jb]) / std[jb]
                            if best is None or cost < best[0]:
                                best = (cost, {ja: va, jb: vb})
            if best:
                break
    # greedy fallback
    if best is None:
        z = x0.copy()
        ch = {}
        for _ in range(10):
            bj = None
            for j in range(len(names)):
                cs = cands(j, 30)
                if len(cs) == 0:
                    continue
                Z = np.tile(z, (len(cs), 1))
                Z[:, j] = cs
                s = 0
                for m, c in models:
                    if m is not None and 1 in list(m.classes_):
                        s = s + m.predict_proba(Z)[:, list(m.classes_).index(1)]
                k = int(np.argmin(s))
                if bj is None or s[k] < bj[0]:
                    bj = (s[k], j, cs[k])
            if bj is None:
                break
            z[bj[1]] = bj[2]
            ch[bj[1]] = bj[2]
            if not flagged(models, z[None])[0]:
                break
        best = (0, ch)

    changes = {}
    for j, v in best[1].items():
        v = float(v)
        if v == int(v):
            v = int(v)
        changes[names[j]] = v
        old = x0[j]
        old = int(old) if old == int(old) else float(old)
        print(f"Change {names[j]} from {old} to {v}")
    print("This is the smallest change found that the models predict clears both Is_LM+ and Is_FE+.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
