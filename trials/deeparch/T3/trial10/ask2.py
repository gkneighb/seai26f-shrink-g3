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
    except ValueError:
        return None


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, rows = load(path)

    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    train_x, train_y = {}, {}
    test_rows = []
    for n, r in enumerate(rows):
        goals = [r[i].strip() for i in goal_idx]
        if all(g == "?" for g in goals):
            test_rows.append(n)
        else:
            for gi in goal_idx:
                v = to_float(r[gi].strip())
                if v is None:
                    continue
                train_x.setdefault(gi, []).append(n)
                train_y.setdefault(gi, []).append(v)

    def feats(n):
        out = []
        for i in feat_idx:
            v = to_float(rows[n][i].strip())
            out.append(np.nan if v is None else v)
        return out

    X_all = np.array([feats(n) for n in range(len(rows))], dtype=float)
    col_med = np.nanmedian(X_all, axis=0) if len(rows) else None
    if col_med is not None:
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        inds = np.where(np.isnan(X_all))
        X_all[inds] = np.take(col_med, inds[1])

    guesses = {}
    for gi in goal_idx:
        name = header[gi]
        if gi in train_x and len(train_x[gi]) > 0:
            Xt = X_all[train_x[gi]]
            yt = np.array(train_y[gi])
            model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
            model.fit(Xt, yt)
            if test_rows:
                preds = model.predict(X_all[test_rows])
            else:
                preds = []
            for n, p in zip(test_rows, preds):
                guesses.setdefault(str(n), {})[name] = float(p)
        else:
            for n in test_rows:
                guesses.setdefault(str(n), {})[name] = 0.0

    only = sys.argv[2:]
    print("Estimated training bill (%s) for the requested configs:" % header[goal_idx[0]])
    for k, v in guesses.items():
        print("row %s: %s" % (k, ", ".join("%s=%.4f" % (a, b) for a, b in v.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
