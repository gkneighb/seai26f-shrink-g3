import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = np.full((len(rows), len(header)), np.nan)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            v = v.strip()
            if v != "?" and v != "":
                try:
                    data[i, j] = float(v)
                except ValueError:
                    pass
    return header, data


def probs(models, M):
    ps = [m.predict_proba(M)[:, list(m.classes_).index(1)] if 1 in m.classes_
          else np.zeros(len(M)) for m in models]
    return np.max(np.vstack(ps), axis=0)


def cand_values(col, k):
    u = np.unique(col)
    if len(u) > k:
        u = np.unique(np.quantile(col, np.linspace(0, 1, k)))
    return u


def search(models, x, X, std, names):
    cur = probs(models, x[None, :])[0]
    print(f"Current model risk (max of LM/FE probability): {cur:.2f}")
    n = len(x)
    for t in [0.5, 0.3, 0.2, 0.1, 0.05, 0.02]:
        if cur < t:
            continue
        best = None
        singles = []
        for j in range(n):
            vals = [v for v in cand_values(X[:, j], 40) if v != x[j]]
            if not vals:
                singles.append((1.0, j, []))
                continue
            M = np.tile(x, (len(vals), 1))
            M[:, j] = vals
            p = probs(models, M)
            singles.append((p.min(), j, vals))
            for v, pp in zip(vals, p):
                if pp < t:
                    c = abs(v - x[j]) / std[j]
                    if best is None or c < best[0]:
                        best = (c, {j: v})
        if best:
            return best[1], t
        singles.sort(key=lambda s: s[0])
        top = [s for s in singles[:12] if s[2]]
        for a, b in itertools.combinations(top, 2):
            va = cand_values(np.array(a[2]), 10)
            vb = cand_values(np.array(b[2]), 10)
            combos = list(itertools.product(va, vb))
            M = np.tile(x, (len(combos), 1))
            for k, (u, v) in enumerate(combos):
                M[k, a[1]] = u
                M[k, b[1]] = v
            p = probs(models, M)
            for k, (u, v) in enumerate(combos):
                if p[k] < t:
                    c = abs(u - x[a[1]]) / std[a[1]] + abs(v - x[b[1]]) / std[b[1]]
                    if best is None or c < best[0]:
                        best = (c, {a[1]: u, b[1]: v})
        if best:
            return best[1], t
        # greedy fallback
        y = x.copy()
        ch = {}
        for _ in range(6):
            bb = None
            for j in range(n):
                vals = [v for v in cand_values(X[:, j], 25) if v != y[j]]
                if not vals:
                    continue
                M = np.tile(y, (len(vals), 1))
                M[:, j] = vals
                p = probs(models, M)
                k = int(np.argmin(p))
                if bb is None or p[k] < bb[0]:
                    bb = (p[k], j, vals[k])
            if bb is None:
                break
            y[bb[1]] = bb[2]
            ch[bb[1]] = bb[2]
            if bb[0] < t:
                return ch, t
    return {}, None


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+")]
    in_idx = [i for i, h in enumerate(header) if i not in goal_idx and not h.endswith("X")]
    names = [header[i] for i in in_idx]
    X = data[:, in_idx]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    models = []
    for g in goal_idx:
        y = data[:, g]
        ok = ~np.isnan(y)
        m = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1,
                                   min_samples_leaf=2)
        m.fit(X[ok], y[ok].astype(int))
        models.append(m)
    x = X[idx].copy()
    actual = {header[g]: data[idx, g] for g in goal_idx}
    print(f"Row {idx} labels: {actual}")
    if all(v == 0 for v in actual.values()):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch, t = search(models, x, X, std, names)
    out = {}
    if ch:
        print(f"Smallest change found (model risk below {t}):")
        for j, v in ch.items():
            v = float(v)
            v = int(v) if v == int(v) else v
            old = x[j]
            old = int(old) if old == int(old) else old
            print(f"  {names[j]}: {old} -> {v}")
            out[names[j]] = v
        y = x.copy()
        for j, v in ch.items():
            y[j] = v
        print(f"Predicted risk after change: {probs(models, y[None, :])[0]:.2f}")
    else:
        print("No small change found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
