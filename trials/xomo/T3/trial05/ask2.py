import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    # drop non-numeric feature columns
    good = []
    for i in feats:
        vals = [r[i] for r in rows if i < len(r) and r[i] != "?"]
        if vals and all(num(v) is not None for v in vals):
            good.append(i)
    feats = good

    def get(r, i):
        if i >= len(r):
            return None
        return num(r[i]) if r[i] != "?" else None

    X = np.array([[get(r, i) if get(r, i) is not None else np.nan for i in feats]
                  for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0) if len(X) else []
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    Y = np.array([[get(r, i) if get(r, i) is not None else np.nan for i in goals]
                  for r in rows], dtype=float)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [k for k in range(len(rows)) if np.all(np.isnan(Y[k]))]
    tset = set(targets)

    from sklearn.ensemble import RandomForestRegressor
    guesses = {}
    for k in targets:
        guesses[str(k)] = {}
    for j, gi in enumerate(goals):
        name = header[gi]
        train = [k for k in range(len(rows))
                 if k not in tset and not np.isnan(Y[k, j])]
        if not targets:
            continue
        if len(train) >= 2:
            m = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=2)
            m.fit(X[train], Y[train, j])
            p = m.predict(X[targets])
        elif train:
            p = np.full(len(targets), Y[train, j].mean())
        else:
            p = np.zeros(len(targets))
        for k, v in zip(targets, p):
            guesses[str(k)][name] = float(v)

    print("Estimates for uncosted plans (random forest trained on costed rows):")
    for k, g in guesses.items():
        print("row", k, {a: round(b, 2) for a, b in g.items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
