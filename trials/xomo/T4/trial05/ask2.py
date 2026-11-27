import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build_features(header, rows):
    cols = [i for i, h in enumerate(header)
            if not h.endswith("X") and not h.endswith("-") and not h.endswith("+")]
    numeric = [i for i in cols if header[i][0].isupper()]
    symbolic = [i for i in cols if not header[i][0].isupper()]
    cats = {i: sorted({r[i] for r in rows if i < len(r) and r[i] != "?"}) for i in symbolic}
    raw = []
    for r in rows:
        f = []
        for i in numeric:
            f.append(tofloat(r[i]) if i < len(r) else None)
        for i in symbolic:
            v = r[i] if i < len(r) else "?"
            for c in cats[i]:
                f.append(1.0 if v == c else 0.0)
        raw.append(f)
    X = np.array([[np.nan if v is None else v for v in f] for f in raw], dtype=float)
    if X.size:
        med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        idx = np.where(~np.isfinite(X))
        X[idx] = med[idx[1]]
    return X


def guess(path, wanted=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    X = build_features(header, rows)
    Y = []
    for r in rows:
        Y.append([tofloat(r[i]) if i < len(r) else None for i in goals])
    if wanted is None:
        targets = [k for k, y in enumerate(Y) if all(v is None for v in y)]
    else:
        targets = [k for k in wanted if 0 <= k < len(rows)]
    tset = set(targets)
    train = [k for k, y in enumerate(Y)
             if k not in tset and all(v is not None for v in y)]
    out = {}
    if not targets:
        return header, goals, out
    if train:
        Xt = X[train]
        Yt = np.array([Y[k] for k in train], dtype=float)
        model = RandomForestRegressor(n_estimators=300, random_state=1, n_jobs=1)
        model.fit(Xt, Yt)
        pred = model.predict(X[targets])
    else:
        pred = np.zeros((len(targets), len(goals)))
    for t, p in zip(targets, pred):
        out[str(t)] = {header[g]: round(float(v), 4) for g, v in zip(goals, p)}
    return header, goals, out


def main():
    path = sys.argv[1]
    wanted = None
    if len(sys.argv) > 2:
        wanted = [int(a) for a in sys.argv[2:]]
    header, goals, out = guess(path, wanted)
    print("Guessed goals (random forest trained on costed plans):")
    for k, g in out.items():
        print("row", k, g)
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    main()
