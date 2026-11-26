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
        return None


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    # Numeric feature columns (upper-case first letter), excluding goals and ignored (trailing X)
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith(("+", "-", "X"))]
    data = []
    for row in rows:
        data.append([num(row[i]) if i < len(row) else None for i in feats])
    # Column stats for normalization
    n = len(feats)
    mins, maxs = [], []
    for j in range(n):
        vals = [d[j] for d in data if d[j] is not None]
        mins.append(min(vals) if vals else 0.0)
        maxs.append(max(vals) if vals else 1.0)
    # Try a model; fall back to heuristic
    scores = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[0.0 if v is None else v for v in d] for d in data])
        y = []
        for row in rows:
            s = 0.0
            for g in gi:
                v = num(row[g]) if g < len(row) else None
                s += v if v else 0.0
            y.append(1 if s > 0 else 0)
        y = np.array(y)
        if 0 < y.sum() < len(y):
            m = RandomForestClassifier(n_estimators=200, random_state=0,
                                       class_weight="balanced", oob_score=True,
                                       min_samples_leaf=2)
            m.fit(X, y)
            p = m.oob_decision_function_[:, 1]
            p = np.nan_to_num(p)
            # Tie-break with complexity-ish heuristic
            scores = list(p)
            return scores, y
    except Exception:
        pass
    # heuristic: normalized sum
    scores = []
    for d in data:
        s = 0.0
        for j, v in enumerate(d):
            if v is None:
                continue
            rng = maxs[j] - mins[j]
            s += (v - mins[j]) / rng if rng else 0
        scores.append(s)
    return scores, None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, y = score_rows(header, rows)
    idx = {h: i for i, h in enumerate(header)}
    loc = idx.get("LOC_method")
    cyc = idx.get("CYCLO_method")

    def tb(i):
        r = rows[i]
        a = num(r[loc]) if loc is not None else 0
        b = num(r[cyc]) if cyc is not None else 0
        return (a or 0) + (b or 0)

    order = sorted(range(len(rows)), key=lambda i: (-scores[i], -tb(i)))
    top = order[:5]
    print("Top 5 smelliest methods (row numbers, 0-based), ranked by predicted smell probability:")
    for i in top:
        print(f"row {i}: score={scores[i]:.3f} LOC={rows[i][loc] if loc is not None else '?'} "
              f"CYCLO={rows[i][cyc] if cyc is not None else '?'}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
