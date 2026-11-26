import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[0].isupper()]

    def cell(r, i):
        return num(r[i]) if i < len(r) else None

    X = [[cell(r, i) for i in feats] for r in rows]
    Y = [[cell(r, i) for i in goals] for r in rows]

    targets = [k for k in range(len(rows)) if all(y is None for y in Y[k])]
    for k in extra:
        if 0 <= k < len(rows) and k not in targets:
            targets.append(k)
    tset = set(targets)

    Xa = np.array([[np.nan if v is None else v for v in r] for r in X], dtype=float)
    keep = [j for j in range(Xa.shape[1]) if not np.all(np.isnan(Xa[:, j]))]
    Xa = Xa[:, keep]
    med = np.nanmedian(Xa, axis=0)
    idx = np.where(np.isnan(Xa))
    Xa[idx] = np.take(med, idx[1])

    guesses = {}
    for k in targets:
        guesses[str(k)] = {}
    for gi, g in enumerate(goals):
        name = header[g]
        tr = [k for k in range(len(rows)) if k not in tset and Y[k][gi] is not None]
        if not targets:
            continue
        if len(tr) >= 5:
            m = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=2)
            m.fit(Xa[tr], np.array([Y[k][gi] for k in tr]))
            pred = m.predict(Xa[targets])
        elif tr:
            mean = sum(Y[k][gi] for k in tr) / len(tr)
            pred = [mean] * len(targets)
        else:
            pred = [0.0] * len(targets)
        for k, p in zip(targets, pred):
            guesses[str(k)][name] = float(p)

    print("Estimated outcomes for uncosted plans (random forest trained on costed rows):")
    for k in targets:
        s = ", ".join(f"{n}={v:.2f}" for n, v in guesses[str(k)].items())
        print(f"row {k}: {s}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
