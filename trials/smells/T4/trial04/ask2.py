import sys
import json

from ask1 import load, build, to_float


def guess(path):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, rows = load(path)
    X, goals, feats = build(header, rows)
    n = len(rows)
    F = X[:, feats].copy()
    med = np.nanmedian(F, axis=0) if n else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(F))
    F[idx] = med[idx[1]]

    G = X[:, goals]
    unknown = np.isnan(G).all(axis=1) if goals else np.zeros(n, bool)
    known = ~unknown
    guesses = {}
    preds = {}
    for k, g in enumerate(goals):
        y = G[:, k]
        mask = known & ~np.isnan(y)
        ym = (y[mask] > 0).astype(int)
        probs = np.zeros(n)
        if mask.sum() > 0 and len(set(ym.tolist())) > 1:
            clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1,
                                         min_samples_leaf=2)
            clf.fit(F[mask], ym)
            p = clf.predict_proba(F)
            probs = p[:, list(clf.classes_).index(1)]
        elif mask.sum() > 0:
            probs[:] = float(ym[0])
        preds[g] = probs

    for i in np.where(unknown)[0]:
        guesses[str(int(i))] = {header[g]: int(preds[g][i] >= 0.5) for g in goals}

    return header, guesses, preds, goals


def main():
    path = sys.argv[1]
    header, guesses, preds, goals = guess(path)
    print("Guesses for new methods (1 = has smell):")
    for r, d in guesses.items():
        both = all(v == 1 for v in d.values())
        desc = ", ".join(f"{k}={v}" for k, v in d.items())
        print(f"  row {r}: {desc}" + ("  -> both" if both and len(d) > 1 else ""))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
