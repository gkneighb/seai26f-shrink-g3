import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        if v.lower() == "true":
            return 1.0
        if v.lower() == "false":
            return 0.0
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    n = len(rows)
    X = np.array([[np.nan if to_num(r[i]) is None else to_num(r[i]) if i < len(r) else np.nan
                   for i in feats] for r in rows], dtype=float)
    Y = [[to_num(r[g]) if g < len(r) else None for g in goals] for r in rows]

    unknown = [k for k in range(n) if all(y is None for y in Y[k])]
    if len(sys.argv) > 2:
        try:
            targets = [int(a) for a in sys.argv[2:]]
        except ValueError:
            targets = unknown
    else:
        targets = unknown
    targets = [t for t in targets if 0 <= t < n]
    tset = set(targets)

    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0) if n else None
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    guesses = {}
    models = {}
    for gi, g in enumerate(goals):
        tr = [k for k in range(n) if k not in tset and Y[k][gi] is not None]
        if not tr:
            models[gi] = None
            continue
        yt = np.array([Y[k][gi] for k in tr])
        classes = set(yt.tolist())
        if len(classes) < 2:
            models[gi] = ("const", float(yt[0]))
            continue
        m = RandomForestClassifier(n_estimators=300, random_state=0,
                                   class_weight="balanced", min_samples_leaf=2, n_jobs=-1)
        m.fit(X[tr], (yt > 0.5).astype(int))
        models[gi] = ("rf", m)

    names = {gi: header[g] for gi, g in enumerate(goals)}
    for t in targets:
        out = {}
        for gi in range(len(goals)):
            mdl = models[gi]
            if mdl is None:
                val = 0
            elif mdl[0] == "const":
                val = int(mdl[1] > 0.5)
            else:
                p = mdl[1].predict_proba(X[t:t + 1])[0]
                cl = list(mdl[1].classes_)
                pr = p[cl.index(1)] if 1 in cl else 0.0
                val = int(pr >= 0.5)
            out[names[gi]] = val
        guesses[str(t)] = out

    print("Guesses for new methods (1 = has the smell):")
    for t in targets:
        o = guesses[str(t)]
        lm = o.get("Is_LM+", 0)
        fe = o.get("Is_FE+", 0)
        if lm and fe:
            s = "both long method and feature envy"
        elif lm:
            s = "long method"
        elif fe:
            s = "feature envy"
        else:
            s = "neither"
        print(f"row {t}: {s}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
