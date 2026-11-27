import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    data = np.array([[np.nan if v.strip() in ("?", "") else float(v) for v in row]
                     for row in rows], dtype=float)
    return header, data


def fit(X, y):
    if len(set(y)) < 2:
        return None, float(y[0]) if len(y) else 0.0
    m = RandomForestClassifier(n_estimators=150, random_state=0, min_samples_leaf=2, n_jobs=-1)
    m.fit(X, y)
    return m, None


def prob(model, const, X):
    if model is None:
        return np.full(len(X), const)
    p = model.predict_proba(X)
    idx = list(model.classes_).index(1)
    return p[:, idx]


def score(models, X):
    return np.max([prob(m, c, X) for m, c in models], axis=0)


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    gi = [header.index(g) for g in GOALS]
    inp = [i for i, h in enumerate(header) if i not in gi and not h.endswith("X")]
    X = data[:, inp]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    names = [header[i] for i in inp]
    models = []
    for g in gi:
        y = np.nan_to_num(data[:, g]).astype(int)
        models.append(fit(X, y))
    std = X.std(axis=0)
    std = np.where(std == 0, 1, std)
    cur = X[row].copy()
    orig = cur.copy()
    start = float(score(models, cur[None, :])[0])
    print(f"Row {row}: model flag score {start:.2f} (actual LM+={data[row, gi[0]]}, FE+={data[row, gi[1]]})")
    thr = 0.5 if start >= 0.5 else start * 0.5
    if all(data[row, g] == 0 for g in gi) and start < 0.5:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cands = []
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        if len(vals) > 40:
            vals = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 41)))
        cands.append(vals)
    changed = set()
    for step in range(6):
        s_now = float(score(models, cur[None, :])[0])
        if s_now < thr:
            break
        best_ok = None
        best_sc = None
        for j in range(X.shape[1]):
            if j in changed:
                continue
            vals = [v for v in cands[j] if v != cur[j]]
            if not vals:
                continue
            M = np.tile(cur, (len(vals), 1))
            M[:, j] = vals
            sc = score(models, M)
            for v, s in zip(vals, sc):
                cost = abs(v - orig[j]) / std[j]
                if s < thr and (best_ok is None or cost < best_ok[0]):
                    best_ok = (cost, j, v)
                if best_sc is None or s < best_sc[0]:
                    best_sc = (s, j, v)
        pick = best_ok if best_ok else (None, best_sc[1], best_sc[2]) if best_sc else None
        if pick is None:
            break
        _, j, v = pick
        cur[j] = v
        changed.add(j)
    changes = {}
    for j in changed:
        v = cur[j]
        v = int(round(v)) if abs(v - round(v)) < 1e-9 else float(v)
        o = orig[j]
        o = int(round(o)) if abs(o - round(o)) < 1e-9 else float(o)
        changes[names[j]] = v
        print(f"Change {names[j]}: {o} -> {v}")
    final = float(score(models, cur[None, :])[0])
    print(f"Predicted flag score after change: {final:.2f}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
