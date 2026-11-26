import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    info = []
    for h in header:
        ignore = h.endswith("X")
        goal = h[-1] in "+-" if h else False
        numeric = h[0].isupper()
        info.append((h, ignore, goal, numeric))
    return info


def encode_column(vals, numeric_like):
    """Return mapping from raw string -> feature float."""
    uniq = sorted(set(vals))
    if numeric_like:
        m = {}
        for u in uniq:
            try:
                m[u] = float(u)
            except ValueError:
                m[u] = -1e9
        return m
    return {u: float(i) for i, u in enumerate(uniq)}


def main(path, row_idx):
    header, rows = load(path)
    info = roles(header)
    goal_i = [i for i, x in enumerate(info) if x[2]][0]
    in_idx = [i for i, x in enumerate(info) if not x[2] and not x[1]]
    names = [header[i] for i in in_idx]

    # goal values
    y_all = []
    for r in rows:
        try:
            y_all.append(float(r[goal_i]))
        except (ValueError, IndexError):
            y_all.append(np.nan)
    y_all = np.array(y_all)
    valid = ~np.isnan(y_all)
    median = float(np.median(y_all[valid]))

    # encoders
    encs = []
    for i in in_idx:
        col = [r[i] for r in rows]
        sym_numeric_like = True
        for v in set(col):
            if v == "?":
                continue
            try:
                float(v)
            except ValueError:
                sym_numeric_like = False
                break
        encs.append(encode_column(col, sym_numeric_like))

    X = np.array([[encs[k][r[i]] for k, i in enumerate(in_idx)] for r in rows])
    Xt, yt = X[valid], y_all[valid]
    models = [
        RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=1).fit(Xt, yt),
        ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=1).fit(Xt, yt),
    ]

    def predict(M):
        return np.mean([m.predict(M) for m in models], axis=0)

    row = rows[row_idx]
    base = X[row_idx].copy()
    base_pred = float(predict(base[None, :])[0])
    actual = y_all[row_idx]
    print(f"Row {row_idx}: actual bill {actual}, model estimate {base_pred:.4f}, typical (median) {median:.4f}")

    if not np.isnan(actual) and actual <= median and base_pred <= median:
        print("This config is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    # candidate values per column (raw strings, excluding current)
    cands = []
    for k, i in enumerate(in_idx):
        vals = sorted({r[i] for r in rows if r[i] != "?"}, key=lambda s: encs[k][s])
        cands.append([v for v in vals if v != row[i]])

    margin = 0.0
    best = None
    ncols = len(in_idx)
    for size in (1, 2, 3):
        found = []
        for combo in itertools.combinations(range(ncols), size):
            lists = [cands[k] for k in combo]
            if any(not l for l in lists):
                continue
            if size == 3:
                lists = [l if len(l) <= 8 else [l[j] for j in np.linspace(0, len(l) - 1, 8).astype(int)] for l in lists]
            prods = list(itertools.product(*lists))
            if not prods:
                continue
            M = np.tile(base, (len(prods), 1))
            for p, vals in enumerate(prods):
                for k, v in zip(combo, vals):
                    M[p, k] = encs[k][v]
            pr = predict(M)
            ok = np.where(pr < median - margin)[0]
            for p in ok:
                found.append((float(pr[p]), combo, prods[p]))
        if found:
            found.sort(key=lambda t: t[0])
            best = found[0]
            break

    if best is None:
        print("No small knob change found that brings the predicted bill under typical.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    pred, combo, vals = best
    changes = {names[k]: v for k, v in zip(combo, vals)}
    print(f"Smallest change found ({len(combo)} knob(s)): predicted bill {pred:.4f} < typical {median:.4f}")
    for k, v in zip(combo, vals):
        print(f"  {names[k]}: {row[in_idx[k]]} -> {v}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))
