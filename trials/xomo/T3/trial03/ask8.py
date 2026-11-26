import sys, csv, json, itertools
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def roles(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append(i)
    return inputs, goals


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def main(argv):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(argv[1])
    inputs, goals = roles(header)
    ridx = header.index("RISKS-")
    X = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in inputs] for r in rows])
    y = np.array([tofloat(r[ridx]) for r in rows])
    meds = np.nanmedian(X, axis=0)
    meds = np.where(np.isnan(meds), 0, meds)
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = meds[j]
    ok = ~np.isnan(y)
    cutoff = np.percentile(y[ok], 75)
    names = [header[i] for i in inputs]
    rown = int(argv[2]) if len(argv) > 2 else 0
    base = X[rown].copy()
    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1, min_samples_leaf=2)
    model.fit(X[ok], y[ok])
    cur = model.predict(base[None])[0]
    print(f"Row {rown}: actual RISKS- = {y[rown]}, model-predicted = {cur:.3f}; "
          f"riskiest-quarter cutoff (75th percentile) = {cutoff:.3f}")
    if y[rown] < cutoff:
        print("This row is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1
    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 15:
            u = np.unique(np.percentile(X[:, j], np.linspace(0, 100, 15)))
        cands.append([v for v in u if v != base[j]])
    target = cutoff  # need predicted < cutoff
    # shift so model prediction for current row aligns: require strict below cutoff
    imp = model.feature_importances_
    order = list(np.argsort(-imp))

    def search(cols):
        combos = [dict()]
        best = None
        lists = [[(j, v) for v in cands[j]] for j in cols]
        batch, meta = [], []
        for combo in itertools.product(*lists):
            x = base.copy()
            cost = 0
            for j, v in combo:
                x[j] = v
                cost += abs(v - base[j]) / rng[j]
            batch.append(x)
            meta.append((cost, combo))
        if not batch:
            return None
        p = model.predict(np.array(batch))
        for pi, (cost, combo) in zip(p, meta):
            if pi < target and (best is None or cost < best[0]):
                best = (cost, combo, pi)
        return best

    result = None
    for j in order:
        pass
    best = None
    for j in range(len(names)):
        b = search([j])
        if b and (best is None or b[0] < best[0]):
            best = b
    if best is None:
        top = order[:10]
        for pair in itertools.combinations(top, 2):
            b = search(list(pair))
            if b and (best is None or b[0] < best[0]):
                best = b
    if best is None:
        # greedy fallback
        x = base.copy()
        chosen = {}
        for _ in range(6):
            bp, bm = model.predict(x[None])[0], None
            for j in range(len(names)):
                for v in cands[j]:
                    t = x.copy()
                    t[j] = v
                    p = model.predict(t[None])[0]
                    if p < bp:
                        bp, bm = p, (j, v)
            if bm is None:
                break
            x[bm[0]] = bm[1]
            chosen[bm[0]] = bm[1]
            if bp < target:
                break
        best = (0, tuple(chosen.items()), model.predict(x[None])[0])
    changes = {}
    for j, v in best[2 - 1]:
        v = float(v)
        changes[names[j]] = int(v) if v == int(v) else round(v, 4)
    print(f"Smallest change found: {changes}; predicted RISKS- becomes {best[2]:.3f} (from {cur:.3f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
