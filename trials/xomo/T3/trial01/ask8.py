import sys, csv, json, itertools
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_f(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def main():
    from sklearn.ensemble import RandomForestRegressor
    path = sys.argv[1]
    ridx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    risk_i = header.index("RISKS-")
    ins = []
    for i, h in enumerate(header):
        if i in goals:
            continue
        if h[-1] == "X":
            continue
        col = [to_f(r[i]) if i < len(r) else np.nan for r in rows]
        if np.all(np.isnan(col)):
            continue
        ins.append(i)
    X = np.array([[to_f(r[i]) if i < len(r) else np.nan for i in ins] for r in rows])
    med = np.nanmedian(X, axis=0)
    for j in range(X.shape[1]):
        X[np.isnan(X[:, j]), j] = med[j]
    y = np.array([to_f(r[risk_i]) for r in rows])
    ok = ~np.isnan(y)
    thr = np.percentile(y[ok], 75)
    names = [header[i] for i in ins]
    model = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=-1)
    model.fit(X[ok], y[ok])
    base = X[ridx].copy()
    base_pred = model.predict([base])[0]
    actual = y[ridx]
    print(f"Row {ridx}: RISKS- = {actual}, model estimate {base_pred:.2f}; "
          f"riskiest-quarter threshold (75th percentile) = {thr:.2f}")
    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1
    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 12:
            u = np.unique(np.percentile(X[:, j], np.linspace(0, 100, 13)))
        cands.append([v for v in u if v != base[j]])
    margin = 1e-9
    # target: predicted below threshold and below the row's own baseline
    best = None
    imp = np.argsort(-model.feature_importances_)

    def evaluate(combo_cols):
        lists = [cands[j] for j in combo_cols]
        combos = list(itertools.product(*lists))
        if not combos:
            return None
        M = np.tile(base, (len(combos), 1))
        for k, j in enumerate(combo_cols):
            M[:, j] = [c[k] for c in combos]
        p = model.predict(M)
        res = None
        for idx in range(len(combos)):
            if p[idx] < thr - margin:
                cost = sum(abs(combos[idx][k] - base[j]) / rng[j]
                           for k, j in enumerate(combo_cols))
                if res is None or cost < res[0]:
                    res = (cost, combo_cols, combos[idx], p[idx])
        return res

    for size, pool in ((1, len(imp)), (2, 10), (3, 7)):
        found = None
        for cc in itertools.combinations(sorted(imp[:pool]), size):
            r = evaluate(cc)
            if r and (found is None or r[0] < found[0]):
                found = r
        if found:
            best = found
            break
    changes = {}
    if best:
        _, cols, vals, p = best
        for j, v in zip(cols, vals):
            changes[names[j]] = float(v)
        print("Smallest change found to leave the riskiest quarter:")
        for j, v in zip(cols, vals):
            print(f"  {names[j]}: {base[j]} -> {v}")
        print(f"Predicted RISKS- after change: {p:.2f} (threshold {thr:.2f})")
    else:
        print("No small change found that brings the plan out of the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
