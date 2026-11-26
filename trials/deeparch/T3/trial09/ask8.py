import sys, json, csv, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor

GOAL = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tofloat(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def candidates(vals, cur, cap=15):
    u = np.unique(vals[~np.isnan(vals)])
    if len(u) > cap:
        q = np.quantile(u, np.linspace(0, 1, cap))
        u = np.unique(np.concatenate([q, [cur]]))
        u = np.array([min(u, key=lambda x: abs(x - v)) for v in q] + [cur])
        u = np.unique(u)
    return [v for v in u if v != cur]


def fmt(v):
    return int(v) if float(v).is_integer() else float(v)


def solve(path, row_idx):
    header, rows = load(path)
    gi = header.index(GOAL)
    in_idx = [i for i, h in enumerate(header)
              if i != gi and not h.endswith("X")]
    names = [header[i] for i in in_idx]
    X = np.array([[tofloat(r[i]) for i in in_idx] for r in rows], float)
    y = np.array([tofloat(r[gi]) for r in rows], float)
    ok = ~np.isnan(y)
    med = float(np.median(y[ok]))
    meds = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), meds, X)

    x0 = Xf[row_idx].copy()
    cost0 = y[row_idx]
    print(f"Typical (median) bill: {med:.4f}")
    print(f"Row {row_idx} bill: {cost0:.4f}")
    if not np.isnan(cost0) and cost0 <= med:
        print("This config is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  random_state=0, n_jobs=-1)
    model.fit(Xf[ok], y[ok])
    base_pred = model.predict(x0[None])[0]
    if np.isnan(cost0):
        cost0 = base_pred
    target = med - 0.02 * abs(med) * 0 - 1e-9
    spread = np.nanstd(Xf, axis=0)
    spread[spread == 0] = 1.0
    cands = [candidates(Xf[:, j], x0[j]) for j in range(len(names))]

    def est(P):
        return cost0 + (model.predict(P) - base_pred)

    best = None
    for k in (1, 2):
        found = []
        for cols in itertools.combinations(range(len(names)), k):
            combos = list(itertools.product(*[cands[c] for c in cols]))
            if not combos:
                continue
            P = np.tile(x0, (len(combos), 1))
            for a, c in enumerate(cols):
                P[:, c] = [cb[a] for cb in combos]
            e = est(P)
            for p, ev in zip(P, e):
                if ev < target:
                    d = sum(abs(p[c] - x0[c]) / spread[c] for c in cols)
                    found.append((d, cols, p.copy(), ev))
        if found:
            best = min(found, key=lambda t: t[0])
            break

    if best is None:
        # greedy fallback
        cur = x0.copy()
        changed = set()
        for _ in range(len(names)):
            bestst = None
            for c in range(len(names)):
                for v in cands[c]:
                    p = cur.copy()
                    p[c] = v
                    ev = est(p[None])[0]
                    if bestst is None or ev < bestst[0]:
                        bestst = (ev, c, p)
            if bestst is None:
                break
            cur = bestst[2]
            changed.add(bestst[1])
            if bestst[0] < target:
                break
        cols = tuple(sorted(changed))
        best = (0, cols, cur, est(cur[None])[0])

    _, cols, p, ev = best
    changes = {}
    for c in cols:
        if p[c] != x0[c]:
            changes[names[c]] = fmt(p[c])
            print(f"Change {names[c]}: {fmt(x0[c])} -> {fmt(p[c])}")
    print(f"Estimated new bill: {ev:.4f} (typical {med:.4f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        sys.exit(1)
    solve(sys.argv[1], int(sys.argv[2]))
