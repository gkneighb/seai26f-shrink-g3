import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return float("nan")
    low = v.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(v)
    except Exception:
        return float("nan")


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X") and i not in goals]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feats]
                  for r in rows], dtype=float)
    Y = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals]
                  for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0) if len(X) else []
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    return goals, X, Y


def guess(header, rows, extra=()):
    goals, X, Y = build(header, rows)
    targets = [n for n in range(len(rows)) if np.all(np.isnan(Y[n]))]
    for n in extra:
        if 0 <= n < len(rows) and n not in targets:
            targets.append(n)
    tset = set(targets)
    train = [n for n in range(len(rows)) if n not in tset]
    out = {}
    for n in targets:
        out[str(n)] = {}
    for k, gi in enumerate(goals):
        name = header[gi]
        tr = [n for n in train if not np.isnan(Y[n, k])]
        if not targets:
            continue
        if not tr:
            for n in targets:
                out[str(n)][name] = 0
            continue
        y = (Y[tr, k] > 0.5).astype(int)
        if len(set(y)) < 2:
            for n in targets:
                out[str(n)][name] = int(y[0])
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=1)
        clf.fit(X[tr], y)
        pred = clf.predict(X[targets])
        for n, p in zip(targets, pred):
            out[str(n)][name] = int(p)
    return out


def main():
    import json
    header, rows = load(sys.argv[1])
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    g = guess(header, rows, extra)
    for n, d in g.items():
        lm = d.get("Is_LM+", 0)
        fe = d.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither smell"
        print(f"row {n}: guess {verdict}")
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main()
