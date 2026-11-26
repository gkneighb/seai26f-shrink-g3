import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = []
    for i, h in enumerate(header):
        if i in goals or i in ignore:
            continue
        if not h[0].isupper():
            continue
        vals = [tofloat(r[i]) if i < len(r) else None for r in data]
        if sum(v is not None for v in vals) == 0:
            continue
        feats.append(i)

    def cell(r, i):
        return r[i] if i < len(r) else "?"

    if len(sys.argv) > 2:
        targets = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    else:
        targets = [k for k, r in enumerate(data) if all(cell(r, g) == "?" for g in goals)]
    tset = set(targets)

    X = np.array([[tofloat(cell(r, i)) if tofloat(cell(r, i)) is not None else np.nan
                   for i in feats] for r in data], dtype=float)
    med = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]

    guesses = {str(t): {} for t in targets}
    for g in goals:
        tr = [k for k, r in enumerate(data)
              if k not in tset and tofloat(cell(r, g)) is not None]
        if not tr:
            for t in targets:
                guesses[str(t)][header[g]] = 0.0
            continue
        y = np.array([tofloat(data[k][g]) for k in tr])
        if targets:
            m = RandomForestRegressor(n_estimators=300, random_state=1, min_samples_leaf=1)
            m.fit(X[tr], y)
            p = m.predict(X[targets])
            for t, v in zip(targets, p):
                guesses[str(t)][header[g]] = float(v)

    print("Estimated outcomes for uncosted plans (random forest trained on costed rows):")
    for t in targets:
        print("row", t, {k: round(v, 2) for k, v in guesses[str(t)].items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
