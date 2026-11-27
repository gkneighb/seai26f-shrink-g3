import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return float("nan")


def build(header, rows):
    import numpy as np
    X = np.array([[to_float(v) for v in r[:len(header)]] + [float("nan")] * (len(header) - len(r))
                  for r in rows], dtype=float)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]
    return X, goals, feats


def rank(path, subset=None):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    header, rows = load(path)
    X, goals, feats = build(header, rows)
    F = X[:, feats].copy()
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(F))
    F[idx] = med[idx[1]]
    n = len(rows)
    score = np.zeros(n)
    for g in goals:
        y = np.nan_to_num(X[:, g], nan=0.0)
        score += y
        if len(set(y.tolist())) > 1:
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1,
                                         min_samples_leaf=3, oob_score=True)
            try:
                clf.fit(F, (y > 0).astype(int))
                p = clf.oob_decision_function_[:, list(clf.classes_).index(1)]
                score += 0.01 * np.nan_to_num(p)
            except Exception:
                pass
    cand = list(range(n)) if subset is None else [i for i in subset if 0 <= i < n]
    cand.sort(key=lambda i: -score[i])
    return header, X, goals, score, cand


def main():
    path = sys.argv[1]
    subset = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, X, goals, score, cand = rank(path, subset)
    top = cand[:5]
    print("Smelliest methods to review first (rows numbered from 0):")
    for i in top:
        flags = ", ".join(f"{header[g]}={int(X[i, g]) if X[i, g] == X[i, g] else '?'}" for g in goals)
        print(f"  row {i}: score={score[i]:.3f} ({flags})")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
