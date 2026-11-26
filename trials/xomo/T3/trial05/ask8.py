import sys, csv, json
import numpy as np
from itertools import combinations
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def analyse(path, rownum):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    risk_i = header.index("RISKS-")
    inputs = []
    for i, h in enumerate(header):
        if i in goals or i in ignore or not h[0].isupper():
            continue
        col = [tofloat(r[i]) if i < len(r) else np.nan for r in rows]
        if np.all(np.isnan(col)):
            continue
        inputs.append(i)
    X = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in inputs] for r in rows])
    med = np.nanmedian(X, axis=0)
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = med[j]
    y = np.array([tofloat(r[risk_i]) for r in rows])
    ok = ~np.isnan(y)
    thr = np.percentile(y[ok], 75)
    names = [header[i] for i in inputs]
    model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=-1)
    model.fit(X[ok], y[ok])

    x0 = X[rownum].copy()
    actual = y[rownum]
    base = model.predict([x0])[0]
    print(f"Row {rownum}: RISKS- = {actual}, model estimate {base:.2f}; "
          f"riskiest quarter starts at RISKS- >= {thr:.2f}")
    if not actual >= thr:
        print("This plan is not in the riskiest quarter; no change needed.")
        return {}

    lo, hi = X.min(0), X.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1)
    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 12:
            u = np.unique(np.percentile(X[:, j], np.linspace(0, 100, 13)))
        cands.append([v for v in u if v != x0[j]])

    def score(xs):
        return model.predict(np.array(xs))[0:]

    target = min(thr, base) - 1e-9
    # target: predicted risk below the quarter threshold
    best = None
    for k in (1, 2):
        pool = []
        meta = []
        for js in combinations(range(X.shape[1]), k):
            def rec(idx, cur, ch):
                if idx == len(js):
                    pool.append(cur.copy()); meta.append(list(ch)); return
                j = js[idx]
                for v in cands[j]:
                    cur[j] = v
                    rec(idx + 1, cur, ch + [(j, v)])
                cur[j] = x0[j]
            rec(0, x0.copy(), [])
        if not pool:
            continue
        pred = model.predict(np.array(pool))
        good = [(sum(abs(v - x0[j]) / rng[j] for j, v in m), m, p)
                for m, p in zip(meta, pred) if p < thr]
        if good:
            best = min(good, key=lambda t: (t[0], t[2]))
            break
    if best is None:
        # greedy fallback
        cur = x0.copy(); ch = {}
        for _ in range(6):
            opts = []
            for j in range(X.shape[1]):
                for v in cands[j]:
                    z = cur.copy(); z[j] = v; opts.append((j, v, z))
            pr = model.predict(np.array([o[2] for o in opts]))
            k = int(np.argmin(pr))
            cur = opts[k][2]; ch[opts[k][0]] = opts[k][1]
            if pr[k] < thr:
                break
        best = (0, list(ch.items()), model.predict([cur])[0])

    changes = {}
    for j, v in best[1]:
        v = float(v)
        changes[names[j]] = int(v) if v == int(v) else round(v, 4)
        print(f"Change {names[j]} from {x0[j]:g} to {v:g}")
    print(f"Predicted RISKS- after change: {best[2]:.2f} (threshold {thr:.2f})")
    return changes


def main():
    path = sys.argv[1]
    rownum = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    changes = analyse(path, rownum)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
