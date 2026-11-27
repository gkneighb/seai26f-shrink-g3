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
    feats = [h for h in header if h not in goals and h[:1].isupper() and not h.endswith("X")]
    cols = {}
    for h in feats:
        vals = [num(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        good = [v for v in vals if v is not None]
        if not good:
            continue
        lo, hi = min(good), max(good)
        cols[h] = (vals, lo, hi)
    scores = []
    for i, r in enumerate(rows):
        gs = 0.0
        for g in goals:
            v = num(r[idx[g]]) if idx[g] < len(r) else None
            if v:
                gs += v
        scores.append(gs)
    return goals, feats, cols, scores, idx


def main():
    header, rows = load(sys.argv[1])
    goals, feats, cols, scores, idx = score_rows(header, rows)
    n = len(rows)
    # Heuristic smelliness (features), used as a tie-breaker / fallback
    key = ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method", "MAXNESTING_method",
           "CFNAMM_method", "CINT_method", "FANOUT_method", "NOLV_method", "CC_method", "CM_method"]
    heur = [0.0] * n
    for h in key:
        if h in cols:
            vals, lo, hi = cols[h]
            rng = (hi - lo) or 1.0
            for i, v in enumerate(vals):
                if v is not None:
                    heur[i] += (v - lo) / rng
    # Combine known labels with a model-based estimate
    try:
        from sklearn.ensemble import RandomForestClassifier
        X = []
        for i in range(n):
            X.append([(cols[h][0][i] if cols[h][0][i] is not None else 0.0) for h in cols])
        pred = [0.0] * n
        y = [1 if s > 0 else 0 for s in scores]
        if 0 < sum(y) < n:
            m = RandomForestClassifier(n_estimators=200, random_state=0, oob_score=True,
                                       min_samples_leaf=2, bootstrap=True)
            m.fit(X, y)
            pred = [p[1] for p in m.oob_decision_function_] if hasattr(m, "oob_decision_function_") else [0] * n
            pred = [0.0 if p != p else p for p in pred]
    except Exception:
        pred = [0.0] * n
    final = [scores[i] * 10 + pred[i] * 2 + heur[i] * 0.1 for i in range(n)]
    order = sorted(range(n), key=lambda i: -final[i])
    best = order[:5]
    print("Smelliest methods (row numbers, 0-based), review these first:")
    for i in best:
        print(f"row {i}: smell labels={scores[i]:.0f}, "
              f"LOC={rows[i][idx['LOC_method']]}, CYCLO={rows[i][idx['CYCLO_method']]}, "
              f"ATFD={rows[i][idx['ATFD_method']]}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
