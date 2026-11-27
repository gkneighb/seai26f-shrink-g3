import sys
import json

from ask1 import load, num


def fmt(v):
    return int(v) if float(v).is_integer() else float(v)


def solve(header, rows, n):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    cols = [i for i, h in enumerate(header)
            if h not in goals and h[:1].isupper() and not h.endswith("X")]

    def feat(r):
        out = []
        for i in cols:
            v = num(r[i]) if i < len(r) and r[i] != "?" else None
            out.append(0.0 if v is None else v)
        return out

    row = rows[n]
    cur = [num(row[g]) if g < len(row) and row[g] != "?" else None for g in gidx]
    print(f"Row {n}: current goals " + ", ".join(f"{g}={c}" for g, c in zip(goals, cur)))
    if all(c is not None and c == 0 for c in cur):
        print("Row is not flagged; no change needed.")
        return {}

    train = [r for k, r in enumerate(rows)
             if k != n and all(gi < len(r) and r[gi] != "?" for gi in gidx)]
    X = np.array([feat(r) for r in train])
    models = []
    for gi in gidx:
        y = np.array([1 if num(r[gi]) == 1 else 0 for r in train])
        if len(y) and 0 < y.sum() < len(y):
            m = RandomForestClassifier(n_estimators=200, random_state=0,
                                       min_samples_leaf=2, n_jobs=1)
            m.fit(X, y)
            models.append(m)
        else:
            models.append(float(y.mean()) if len(y) else 0.0)

    def risk(M):
        res = np.zeros(len(M))
        for m in models:
            if isinstance(m, float):
                p = np.full(len(M), m)
            else:
                p = m.predict_proba(M)[:, 1]
            res = np.maximum(res, p)
        return res

    base = np.array(feat(row))
    allX = np.array([feat(r) for r in rows])
    spread = allX.max(axis=0) - allX.min(axis=0)
    spread[spread == 0] = 1.0
    cands = []
    for j in range(len(cols)):
        u = np.unique(allX[:, j])
        if len(u) > 40:
            u = np.unique(np.quantile(allX[:, j], np.linspace(0, 1, 41)))
        cands.append(u)

    print(f"Model risk now: {risk(base[None, :])[0]:.2f}")
    thr = 0.5

    # single-column search
    best = None
    for j, u in enumerate(cands):
        M = np.tile(base, (len(u), 1))
        M[:, j] = u
        r = risk(M)
        for v, rv in zip(u, r):
            if v == base[j]:
                continue
            if rv < thr:
                cost = abs(v - base[j]) / spread[j]
                if best is None or cost < best[0]:
                    best = (cost, j, v)
    changes = {}
    if best:
        _, j, v = best
        changes[header[cols[j]]] = fmt(v)
    else:
        # greedy multi-column
        cur_x = base.copy()
        used = set()
        for _ in range(len(cols)):
            bb = None
            for j, u in enumerate(cands):
                if j in used:
                    continue
                M = np.tile(cur_x, (len(u), 1))
                M[:, j] = u
                r = risk(M)
                for v, rv in zip(u, r):
                    cost = abs(v - base[j]) / spread[j] + 1e-9
                    sc = rv + 0.01 * cost
                    if bb is None or sc < bb[0]:
                        bb = (sc, j, v, rv)
            if bb is None:
                break
            _, j, v, rv = bb
            used.add(j)
            cur_x[j] = v
            changes[header[cols[j]]] = fmt(v)
            if rv < thr:
                break
    newx = base.copy()
    for k, v in changes.items():
        newx[cols.index(header.index(k))] = v
    print(f"Model risk after change: {risk(newx[None, :])[0]:.2f}")
    print("Smallest change to un-flag:")
    for k, v in changes.items():
        print(f"  {k}: {row[header.index(k)]} -> {v}")
    return changes


def main():
    header, rows = load(sys.argv[1])
    n = int(sys.argv[2])
    changes = solve(header, rows, n)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
