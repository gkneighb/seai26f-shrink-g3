import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def num(v):
    if v is None:
        return None
    v = v.strip()
    if v == "?" or v == "":
        return None
    t = v.lower()
    if t == "true":
        return 1.0
    if t == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    # feature columns: numeric, not goals, not ending in X
    feats = [i for i, h in enumerate(header)
             if i not in gi and not h.endswith("X") and h[:1].isupper()]
    X = []
    Y = []
    for row in rows:
        X.append([num(row[i]) if i < len(row) else None for i in feats])
        Y.append([(num(row[i]) or 0.0) if i < len(row) else 0.0 for i in gi])
    n = len(rows)
    # heuristic score from goals when available (known labels), plus model
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        A = np.array([[0.0 if v is None else v for v in r] for r in X])
        Yn = np.array(Y)
        combined = Yn.sum(axis=1) if Yn.size else np.zeros(n)
        label = (combined > 0).astype(int)
        if label.sum() > 0 and label.sum() < n:
            m = RandomForestClassifier(n_estimators=200, random_state=1,
                                       oob_score=True, bootstrap=True,
                                       min_samples_leaf=2, n_jobs=-1)
            m.fit(A, label)
            p = m.oob_decision_function_[:, 1]
            p = np.nan_to_num(p)
            score = combined * 10 + p  # known labels first, then model
        else:
            score = combined
        return list(score), combined
    except Exception:
        return [sum(y) for y in Y], [sum(y) for y in Y]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    score, combined = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            order = [i for i in order if i in set(sel)]
        except ValueError:
            pass
    top = order[:5]
    print("Smelliest methods (row numbers, best first):")
    for i in top:
        print("row", i, "goal sum", combined[i], "score", round(float(score[i]), 3))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
