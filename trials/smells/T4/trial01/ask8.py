import sys
import json

from ask1 import load, num
from ask2 import feature_cols, build_matrix


def clean(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def fit_models(header, rows, t, X, goals):
    from sklearn.ensemble import RandomForestClassifier
    models = []
    for g in goals:
        tr = [i for i in range(len(rows)) if i != t and g < len(rows[i]) and num(rows[i][g]) is not None]
        y = [1 if num(rows[i][g]) > 0 else 0 for i in tr]
        if len(set(y)) < 2:
            models.append((None, y[0] if y else 0))
            continue
        m = RandomForestClassifier(n_estimators=300, random_state=0,
                                   class_weight="balanced", min_samples_leaf=2)
        m.fit(X[tr], y)
        models.append((m, None))
    return models


def probs(models, Z):
    import numpy as np
    out = np.zeros(len(Z))
    for m, c in models:
        if m is None:
            p = np.full(len(Z), float(c))
        else:
            p = m.predict_proba(Z)[:, 1]
        out = np.maximum(out, p)
    return out


def candidates(col, cur, k=15):
    import numpy as np
    u = np.unique(np.append(col, 0.0))
    if len(u) > k:
        u = np.unique(np.concatenate([np.quantile(col, np.linspace(0, 1, k)), [0.0]]))
    return [v for v in u if v != cur]


def solve(header, rows, t):
    import numpy as np
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = feature_cols(header)
    X = np.array(build_matrix(rows, feats), dtype=float)
    models = fit_models(header, rows, t, X, goals)
    x0 = X[t].copy()
    p0 = float(probs(models, x0[None, :])[0])
    thr = 0.5 if p0 >= 0.5 else p0 * 0.5
    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0
    cands = [candidates(X[:, j], x0[j]) for j in range(len(feats))]

    # single-column changes
    best = None
    for j in range(len(feats)):
        if not cands[j]:
            continue
        Z = np.tile(x0, (len(cands[j]), 1))
        Z[:, j] = cands[j]
        p = probs(models, Z)
        for v, pp in zip(cands[j], p):
            if pp < thr:
                c = abs(v - x0[j]) / rng[j]
                if best is None or c < best[0]:
                    best = (c, {j: v}, pp)
    if best:
        return best, p0, feats, x0

    # pairs among most promising columns
    imp = np.zeros(len(feats))
    for m, _ in models:
        if m is not None:
            imp += m.feature_importances_
    top = [j for j in np.argsort(-imp)[:10] if cands[j]]
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            ja, jb = top[a], top[b]
            combos = [(va, vb) for va in cands[ja] for vb in cands[jb]]
            Z = np.tile(x0, (len(combos), 1))
            Z[:, ja] = [c[0] for c in combos]
            Z[:, jb] = [c[1] for c in combos]
            p = probs(models, Z)
            for (va, vb), pp in zip(combos, p):
                if pp < thr:
                    c = abs(va - x0[ja]) / rng[ja] + abs(vb - x0[jb]) / rng[jb]
                    if best is None or c < best[0]:
                        best = (c, {ja: va, jb: vb}, pp)
    if best:
        return best, p0, feats, x0

    # greedy fallback
    cur = x0.copy()
    changes = {}
    curp = p0
    for _ in range(len(feats)):
        step = None
        for j in range(len(feats)):
            if not cands[j]:
                continue
            Z = np.tile(cur, (len(cands[j]), 1))
            Z[:, j] = cands[j]
            p = probs(models, Z)
            k = int(np.argmin(p))
            if p[k] < curp - 1e-9 and (step is None or p[k] < step[0]):
                step = (p[k], j, cands[j][k])
        if step is None:
            break
        curp, j, v = step
        cur[j] = v
        changes[j] = v
        if curp < thr:
            break
    cost = sum(abs(v - x0[j]) / rng[j] for j, v in changes.items())
    return (cost, changes, curp), p0, feats, x0


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    (cost, ch, pp), p0, feats, x0 = solve(header, rows, t)
    changes = {header[feats[j]]: clean(v) for j, v in ch.items()}
    print(f"Row {t}: model's flag probability (max over Long Method / Feature Envy) is {p0:.2f}.")
    if changes:
        print("Smallest change found that un-flags it (both smells predicted 0):")
        for j, v in ch.items():
            print(f"  {header[feats[j]]}: {clean(x0[j])} -> {clean(v)}")
        print(f"Resulting flag probability: {pp:.2f}")
    else:
        print("No change to the input columns was found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
