import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


def main(argv):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import cross_val_predict

    header, data = load(argv[1])
    header = [h.strip() for h in header]
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    # feature matrix
    cols = []
    for j in feats:
        raw = [r[j].strip() if j < len(r) else "?" for r in data]
        vals = [to_float(v) if v != "?" else None for v in raw]
        numeric = all(v is not None for v, s in zip(vals, raw) if s != "?")
        if not numeric:
            cats = {}
            vals = [None if s == "?" else cats.setdefault(s, len(cats)) for s in raw]
        known = [v for v in vals if v is not None]
        med = float(np.median(known)) if known else 0.0
        cols.append([med if v is None else float(v) for v in vals])
    X = np.array(cols).T if cols else np.zeros((len(data), 0))

    def gval(r, g):
        return r[g].strip() if g < len(r) else "?"

    explicit = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    if explicit is not None:
        targets = explicit
    else:
        targets = [i for i, r in enumerate(data) if all(gval(r, g) == "?" for g in goals)]
    tset = set(targets)

    guesses = {str(t): {} for t in targets}
    for g in goals:
        name = header[g]
        train = [i for i, r in enumerate(data)
                 if i not in tset and gval(r, g) != "?" and to_float(gval(r, g)) is not None]
        if not train:
            continue
        y = np.array([float(data[i][g]) for i in train])
        Xt = X[train]
        models = [RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1),
                  GradientBoostingRegressor(random_state=0)]
        if len(train) >= 10:
            try:
                cv = min(5, len(train))
                p = np.mean([cross_val_predict(m, Xt, y, cv=cv) for m in models], axis=0)
                mae = float(np.mean(np.abs(p - y)))
                print(f"Cross-validated mean absolute error on known runs for {name}: {mae:.4g} "
                      f"(mean bill {y.mean():.4g})")
            except Exception:
                pass
        for m in models:
            m.fit(Xt, y)
        if targets:
            Xp = X[targets]
            pred = np.mean([m.predict(Xp) for m in models], axis=0)
            for t, v in zip(targets, pred):
                guesses[str(t)][name] = float(v)
                print(f"Row {t}: estimated {name} = {v:.4g}")

    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
