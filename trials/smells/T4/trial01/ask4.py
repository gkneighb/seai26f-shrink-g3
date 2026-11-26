import sys
import json

from ask1 import load, num


def goal_sum(row, gi):
    s = 0.0
    seen = False
    for g in gi:
        v = num(row[g]) if g < len(row) else None
        if v is not None:
            seen = True
            s += 1.0 if v > 0 else 0.0
    return s if seen else None


def run(header, rows):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from ask2 import feature_cols, build_matrix

    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = feature_cols(header)
    X = np.array(build_matrix(rows, feats), dtype=float)
    y = [goal_sum(r, gi) for r in rows]
    loc_i = header.index("LOC_method") if "LOC_method" in header else None
    locs = [(num(r[loc_i]) or 0.0) if loc_i is not None and loc_i < len(r) else 0.0
            for r in rows]

    flagged = []
    model, thr = None, None
    last_fit = -1
    warm = 20
    for i in range(len(rows)):
        flag = False
        if i < warm:
            if i >= 4:
                prior = np.array(locs[:i])
                flag = locs[i] >= np.percentile(prior, 75) and locs[i] > 0
        else:
            if model is None or i - last_fit >= 10:
                tr = [j for j in range(i) if y[j] is not None]
                yt = np.array([y[j] for j in tr])
                if len(tr) >= 10 and yt.std() > 0:
                    m = RandomForestRegressor(n_estimators=100, random_state=0,
                                              min_samples_leaf=2, oob_score=True,
                                              n_jobs=-1)
                    m.fit(X[tr], yt)
                    oob = np.nan_to_num(m.oob_prediction_)
                    model = m
                    thr = float(np.percentile(oob, 75))
                else:
                    model, thr = None, None
                last_fit = i
            if model is not None:
                p = float(model.predict(X[i:i + 1])[0])
                flag = p >= thr and p > 0
            else:
                prior = np.array(locs[:i])
                flag = locs[i] >= np.percentile(prior, 75) and locs[i] > 0
        if flag:
            flagged.append(i)
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders "
          f"(long method / feature envy), using only earlier rows:")
    print("Rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
