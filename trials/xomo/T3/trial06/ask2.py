import csv
import json
import sys


def is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, rows = load(path)
    explicit = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]

    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = []
    for i, h in enumerate(header):
        if i in goals or i in ignore or not h[:1].isupper():
            continue
        vals = [r[i] for r in rows if i < len(r) and r[i] != "?"]
        if vals and all(is_num(v) for v in vals):
            feats.append(i)

    def get(r, i):
        if i < len(r) and r[i] != "?" and is_num(r[i]):
            return float(r[i])
        return np.nan

    X = np.array([[get(r, i) for i in feats] for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    Y = np.array([[get(r, i) for i in goals] for r in rows], dtype=float)

    if explicit:
        targets = [t for t in explicit if 0 <= t < len(rows)]
    else:
        targets = [k for k in range(len(rows)) if np.all(np.isnan(Y[k]))]
    tset = set(targets)
    train_mask = np.array([k not in tset for k in range(len(rows))])

    guesses = {str(t): {} for t in targets}
    for j, gi in enumerate(goals):
        name = header[gi]
        m = train_mask & ~np.isnan(Y[:, j])
        if m.sum() == 0 or not targets:
            for t in targets:
                guesses[str(t)][name] = 0.0
            continue
        model = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=1)
        model.fit(X[m], Y[m, j])
        pred = model.predict(X[targets]) if targets else []
        for t, p in zip(targets, pred):
            guesses[str(t)][name] = float(p)

    print("Estimated outcomes for uncosted plans (random forest trained on costed rows):")
    for t in targets:
        g = guesses[str(t)]
        print("row %d: " % t + ", ".join("%s=%.2f" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
