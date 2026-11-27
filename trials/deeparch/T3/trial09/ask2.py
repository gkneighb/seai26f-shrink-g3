import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if len(r) > 0]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]

    X_all = []
    Y_all = []
    for r in rows:
        X_all.append([to_float(r[i]) for i in feat_idx])
        Y_all.append([to_float(r[i]) for i in goal_idx])

    # medians for missing features
    Xa = np.array([[np.nan if v is None else v for v in x] for x in X_all], dtype=float)
    med = np.nanmedian(Xa, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    inds = np.where(np.isnan(Xa))
    Xa[inds] = np.take(med, inds[1])

    Ya = np.array([[np.nan if v is None else v for v in y] for y in Y_all], dtype=float)

    unknown = [i for i in range(len(rows)) if np.all(np.isnan(Ya[i]))]
    known = [i for i in range(len(rows)) if not np.any(np.isnan(Ya[i]))]

    # optional row numbers on the command line: restrict reporting
    guesses = {}
    from sklearn.ensemble import RandomForestRegressor

    preds = {}
    if known and unknown:
        Xk = Xa[known]
        Yk = Ya[known]
        for j, gi in enumerate(goal_idx):
            model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
            model.fit(Xk, Yk[:, j])
            p = model.predict(Xa[unknown])
            preds[gi] = p
    elif unknown:
        for gi in goal_idx:
            preds[gi] = np.zeros(len(unknown))

    for k, ri in enumerate(unknown):
        guesses[str(ri)] = {header[gi]: float(preds[gi][k]) for gi in goal_idx}

    print("Estimated training bill (%s) for the requested configs:" % ", ".join(header[i] for i in goal_idx))
    for ri in unknown:
        print("Row %d: %s" % (ri, guesses[str(ri)]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
