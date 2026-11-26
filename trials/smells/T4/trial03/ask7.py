import sys
import json

from ask1 import load, to_float


def feature_cols(header):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]
    return goals, numeric


def heuristic(header, numeric, X):
    import numpy as np
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    pos = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
           "MAXNESTING_method", "NOLV_method", "CFNAMM_method",
           "FANOUT_method", "CINT_method"]
    h = np.zeros(len(X))
    for j, c in enumerate(numeric):
        if header[c] in pos:
            h += Z[:, j]
        elif header[c] == "LAA_method":
            h -= 0.5 * Z[:, j]
    return h


def goal_value(row, goals):
    s = 0.0
    for g in goals:
        v = to_float(row[g]) if g < len(row) else float("nan")
        if v == v:
            s += v
    return s


def run(path, n_label=8, k=12):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, rows = load(path)
    goals, numeric = feature_cols(header)
    n = len(rows)
    X = np.array([[to_float(r[c]) if c < len(r) else float("nan") for c in numeric]
                  for r in rows], dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    h = heuristic(header, numeric, X)
    order = sorted(range(n), key=lambda i: (-h[i], i))

    n_label = min(n_label, 12, n)
    top = order[:max(n_label, min(n, 60))]
    chosen = list(top[:n_label // 2])
    rest = top[n_label // 2:]
    m = n_label - len(chosen)
    if rest and m > 0:
        step = max(1, len(rest) // m)
        for t in range(m):
            idx = min(len(rest) - 1, t * step)
            if rest[idx] not in chosen:
                chosen.append(rest[idx])
    labelled = chosen[:12]

    lab = {i: goal_value(rows[i], goals) for i in labelled}
    y = np.array([1 if lab[i] > 0 else 0 for i in labelled])

    hr = np.argsort(np.argsort(h)) / max(1, n - 1)
    score = hr.copy()
    if len(set(y)) > 1:
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=-1)
        clf.fit(X[labelled], y)
        score = score + 2 * clf.predict_proba(X)[:, 1]
    for i in labelled:
        score[i] = hr[i] + 3 * lab[i]
        if lab[i] > 0:
            score[i] += 5
        else:
            score[i] -= 1
    picks = sorted(range(n), key=lambda i: (-score[i], i))[:k]
    return labelled, picks, lab


def main():
    path = sys.argv[1]
    labelled, picks, lab = run(path)
    print("Twelve methods to deep-review, best first (rows numbered from 0):")
    for i in picks:
        note = f" (labelled, smell count {lab[i]:g})" if i in lab else ""
        print(f"  row {i}{note}")
    print("Ranking combines size/complexity/foreign-data metrics with a model "
          f"trained on the goals of {len(labelled)} inspected rows.")
    print("RESULT " + json.dumps({"labelled": [int(i) for i in labelled],
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
