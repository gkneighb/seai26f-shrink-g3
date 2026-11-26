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
    cols = [h for h in header if h not in goals and h[:1].isupper() and not h.endswith("X")]
    # numeric matrix
    data = [[num(x) if x != "?" else None for x in row] for row in rows]
    # column stats for normalization
    stats = {}
    for h in cols:
        vals = [d[idx[h]] for d in data if idx[h] < len(d) and d[idx[h]] is not None]
        if vals:
            mn, mx = min(vals), max(vals)
            stats[h] = (mn, mx)
    # heuristic smell score from size/complexity/coupling metrics
    weights = {"LOC_method": 1, "CYCLO_method": 1, "MAXNESTING_method": 1,
               "NOLV_method": 0.5, "ATFD_method": 1.5, "FDP_method": 1,
               "CFNAMM_method": 0.7, "FANOUT_method": 0.5, "CINT_method": 0.5,
               "CDISP_method": 0.3, "NOP_method": 0.5, "LAA_method": -0.5}
    scores = []
    for n, d in enumerate(data):
        s = 0.0
        for h, w in weights.items():
            if h in stats and idx[h] < len(d) and d[idx[h]] is not None:
                mn, mx = stats[h]
                if mx > mn:
                    s += w * (d[idx[h]] - mn) / (mx - mn)
        # supervised signal if labels exist
        scores.append(s)
    # try learned model
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[(v if v is not None else 0.0) for v in
                       [d[idx[h]] for h in cols]] for d in data])
        ys = []
        for g in goals:
            ys.append(np.array([1 if (d[idx[g]] == 1) else 0 for d in data]))
        y = np.maximum.reduce(ys) if ys else None
        if y is not None and y.sum() > 0 and y.sum() < len(y):
            m = RandomForestClassifier(n_estimators=200, random_state=0,
                                       oob_score=True, min_samples_leaf=2)
            m.fit(X, y)
            p = m.oob_decision_function_[:, 1]
            p = np.nan_to_num(p)
            mx = max(scores) or 1
            scores = [float(p[i]) + 0.1 * scores[i] / mx for i in range(len(scores))]
    except Exception:
        pass
    return scores, goals, idx, data


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, goals, idx, data = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    best = order[:5]
    print("Top 5 smelliest methods (row numbers, score):")
    for i in best:
        info = ", ".join(f"{g}={rows[i][idx[g]]}" for g in goals)
        print(f"row {i}: score={scores[i]:.3f} {info}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
