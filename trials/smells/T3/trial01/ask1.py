import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [idx["Is_LM+"], idx["Is_FE+"]]
    gset = set(goals)
    feats = [i for i, h in enumerate(header) if i not in gset and h[:1].isupper()
             and not h.endswith("X")]
    data = [[num(r[i]) if i < len(r) else 0.0 for i in feats] for r in rows]
    y = []
    for r in rows:
        y.append(sum(num(r[g]) for g in goals if g < len(r)))
    scores = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array(data)
        yy = np.array([1 if v > 0 else 0 for v in y])
        if yy.sum() > 0 and yy.sum() < len(yy):
            m = RandomForestClassifier(n_estimators=200, random_state=0,
                                       class_weight="balanced", oob_score=True,
                                       min_samples_leaf=2, n_jobs=-1)
            m.fit(X, yy)
            p = m.oob_decision_function_[:, 1]
            p = np.nan_to_num(p)
            # combine with known labels as tiebreak
            scores = [float(p[i]) + 0.5 * y[i] for i in range(len(rows))]
    except Exception:
        scores = None
    if scores is None:
        scores = [v for v in y]
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    print("Top smelliest methods (row numbers, score):")
    for i in top:
        print(i, round(scores[i], 3))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
