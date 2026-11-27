import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_features


def raw_value(header, rows, i, X, j, v):
    """Return output value for encoded value v of feature column j."""
    if header[i][:1].isupper():
        return int(v) if float(v).is_integer() else float(v)
    for n in range(len(rows)):
        if X[n][j] == v and i < len(rows[n]) and rows[n][i].strip() not in ("?", ""):
            return rows[n][i].strip()
    return v


def recommend(header, rows, target):
    gi = goal_indices(header)
    fi = feature_indices(header, gi)
    X = build_features(header, rows, fi)
    ri = header.index("RISKS-")
    risk = [to_float(r[ri]) if ri < len(r) else None for r in rows]
    train = [n for n, v in enumerate(risk) if v is not None]
    y = np.array([risk[n] for n in train])
    thresh = float(np.quantile(y, 0.75))
    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
    model.fit(X[train], y)
    cur = X[target].copy()
    base = float(model.predict(cur.reshape(1, -1))[0])
    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0

    opts = []
    for j in range(len(fi)):
        for v in np.unique(X[:, j]):
            if v != cur[j]:
                opts.append((j, float(v), abs(v - cur[j]) / rng[j]))

    def evaluate(cands):
        M = np.tile(cur, (len(cands), 1))
        for k, combo in enumerate(cands):
            for (j, v, c) in combo:
                M[k][j] = v
        return model.predict(M)

    best = None
    singles = [(o,) for o in opts]
    if singles:
        p = evaluate(singles)
        ok = [(sum(o[2] for o in s), s) for s, pv in zip(singles, p) if pv < thresh]
        if ok:
            best = min(ok, key=lambda t: t[0])[1]
    if best is None and singles:
        pairs = []
        for a in range(len(opts)):
            for b in range(a + 1, len(opts)):
                if opts[a][0] != opts[b][0]:
                    pairs.append((opts[a], opts[b]))
        if pairs:
            p = evaluate(pairs)
            ok = [(sum(o[2] for o in s), s) for s, pv in zip(pairs, p) if pv < thresh]
            if ok:
                best = min(ok, key=lambda t: t[0])[1]
    if best is None:
        # greedy fallback
        chosen = []
        used = set()
        state = cur.copy()
        for _ in range(len(fi)):
            cands = [(o,) for o in opts if o[0] not in used]
            if not cands:
                break
            M = np.tile(state, (len(cands), 1))
            for k, c in enumerate(cands):
                M[k][c[0][0]] = c[0][1]
            p = model.predict(M)
            k = int(np.argmin(p))
            chosen.append(cands[k][0])
            used.add(cands[k][0][0])
            state[cands[k][0][0]] = cands[k][0][1]
            if p[k] < thresh:
                break
        best = tuple(chosen)

    changes = {}
    for (j, v, c) in best or ():
        changes[header[fi[j]]] = raw_value(header, rows, fi[j], X, j, v)
    newM = cur.copy()
    for (j, v, c) in best or ():
        newM[j] = v
    newp = float(model.predict(newM.reshape(1, -1))[0])
    return changes, thresh, risk[target], base, newp


def main():
    path = sys.argv[1]
    target = int(sys.argv[2])
    header, rows = load(path)
    changes, thresh, actual, base, newp = recommend(header, rows, target)
    print(f"Row {target}: RISKS- = {actual}; riskiest-quarter cutoff (75th percentile) = {thresh:g}.")
    print(f"Model-predicted RISKS- now: {base:.3f}")
    if changes:
        print("Smallest recommended change:")
        for k, v in changes.items():
            print(f"  set {k} to {v}")
        print(f"Model-predicted RISKS- after change: {newp:.3f} (below cutoff {thresh:g})"
              if newp < thresh else
              f"Model-predicted RISKS- after change: {newp:.3f} (best found)")
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
