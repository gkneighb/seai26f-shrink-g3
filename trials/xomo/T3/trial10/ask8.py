import sys, csv, json
import numpy as np
from itertools import combinations


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def main():
    from sklearn.ensemble import RandomForestRegressor
    path = sys.argv[1]
    rown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goal = header.index("RISKS-")
    inputs = []
    for i, h in enumerate(header):
        if h.endswith("+") or h.endswith("-") or h.endswith("X"):
            continue
        col = [num(r[i]) for r in rows]
        if all(np.isnan(c) for c in col):
            continue
        inputs.append(i)
    X = np.array([[num(r[i]) for i in inputs] for r in rows])
    y = np.array([num(r[goal]) for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xf = np.where(np.isnan(X), med, X)
    ok = ~np.isnan(y)
    thr = np.percentile(y[ok], 75)
    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(Xf[ok], y[ok])
    names = [header[i] for i in inputs]
    base = Xf[rown].copy()
    cur = float(y[rown]) if not np.isnan(y[rown]) else float(model.predict([base])[0])
    pred0 = float(model.predict([base])[0])
    print(f"Row {rown}: RISKS- = {cur:.3f}; riskiest-quarter threshold = {thr:.3f}; model estimate = {pred0:.3f}")

    rng = Xf.max(axis=0) - Xf.min(axis=0)
    rng = np.where(rng == 0, 1, rng)
    cands = []
    for j in range(len(inputs)):
        u = np.unique(Xf[:, j])
        if len(u) > 12:
            u = np.unique(np.quantile(Xf[:, j], np.linspace(0, 1, 12)))
        u = [v for v in u if v != base[j]]
        cands.append(u)
    target = thr - 1e-9
    margin = 0.02 * (np.nanmax(y) - np.nanmin(y))

    def search(k):
        mats, meta = [], []
        for cols in combinations(range(len(inputs)), k):
            def rec(idx, chosen):
                if idx == len(cols):
                    m = base.copy()
                    for c, v in chosen:
                        m[c] = v
                    mats.append(m)
                    meta.append(list(chosen))
                    return
                for v in cands[cols[idx]]:
                    rec(idx + 1, chosen + [(cols[idx], v)])
            rec(0, [])
        if not mats:
            return None
        M = np.array(mats)
        p = model.predict(M)
        best = None
        for m, ch, pv in zip(mats, meta, p):
            if pv < thr - margin:
                cost = sum(abs(v - base[c]) / rng[c] for c, v in ch)
                if best is None or cost < best[0]:
                    best = (cost, ch, pv)
        return best

    best = None
    for k in (1, 2):
        best = search(k)
        if best:
            break
    changes = {}
    if best:
        ch, pv = best[1], best[2]
    else:
        v = base.copy()
        ch = []
        pv = pred0
        used = set()
        for _ in range(len(inputs)):
            if pv < thr - margin:
                break
            bestc = None
            for j in range(len(inputs)):
                if j in used:
                    continue
                for val in cands[j]:
                    t = v.copy()
                    t[j] = val
                    p = float(model.predict([t])[0])
                    if bestc is None or p < bestc[0]:
                        bestc = (p, j, val)
            if bestc is None:
                break
            pv, j, val = bestc
            v[j] = val
            used.add(j)
            ch.append((j, val))
    for c, val in ch:
        val = float(val)
        if val == int(val):
            val = int(val)
        changes[names[c]] = val
    print("Recommended smallest change:")
    for c, val in ch:
        print(f"  {names[c]}: {base[c]:g} -> {changes[names[c]]}")
    print(f"Model-predicted RISKS- after change: {pv:.3f} (threshold {thr:.3f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
