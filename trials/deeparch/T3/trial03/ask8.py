import sys
import csv
import json
import itertools
import statistics


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def jsonval(v):
    if float(v).is_integer():
        return int(v)
    return float(v)


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, rows = load(path)
    row_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    goal = "Aws-theano-"
    gi = header.index(goal)
    inputs = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    names = [header[i] for i in inputs]

    n = len(rows)
    X = np.full((n, len(inputs)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(inputs):
            v = to_num(row[i]) if i < len(row) else None
            if v is not None:
                X[r, c] = v
    y = np.array([to_num(r[gi]) if gi < len(r) and to_num(r[gi]) is not None else np.nan
                  for r in rows])

    ok = ~np.isnan(y)
    median = float(np.median(y[ok]))
    med_x = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med_x, X)

    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    model.fit(Xf[ok], y[ok])

    base = Xf[row_idx].copy()
    actual = y[row_idx]
    pred0 = float(model.predict(base[None, :])[0])
    print(f"Typical (median) {goal}: {median:.4f}")
    print(f"Row {row_idx}: actual {actual:.4f}, model estimate {pred0:.4f}")

    if not np.isnan(actual) and actual < median and pred0 < median:
        print("This row is already under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cands = []
    rng = []
    for c in range(len(inputs)):
        vals = np.unique(Xf[:, c])
        cands.append(vals)
        rng.append((vals.max() - vals.min()) or 1.0)

    def search(k):
        best = None
        fallback = None
        for cols in itertools.combinations(range(len(inputs)), k):
            options = [[v for v in cands[c] if v != base[c]] for c in cols]
            combos = list(itertools.product(*options))
            if not combos:
                continue
            M = np.tile(base, (len(combos), 1))
            for j, c in enumerate(cols):
                M[:, c] = [cb[j] for cb in combos]
            p = model.predict(M)
            for idx, cb in enumerate(combos):
                dist = sum(abs(cb[j] - base[c]) / rng[c] for j, c in enumerate(cols))
                if p[idx] < median:
                    if best is None or dist < best[0]:
                        best = (dist, cols, cb, p[idx])
                if fallback is None or p[idx] < fallback[3]:
                    fallback = (dist, cols, cb, p[idx])
        return best, fallback

    chosen = None
    fb = None
    for k in (1, 2, 3):
        best, fallback = search(k)
        if fallback and (fb is None or fallback[3] < fb[3]):
            fb = fallback
        if best:
            chosen = best
            break

    if chosen is None:
        chosen = fb
        print("No change of up to 3 knobs is predicted to get under the median; "
              "reporting the best found.")
    if chosen is None:
        print("No candidate changes found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    dist, cols, cb, p = chosen
    changes = {}
    for j, c in enumerate(cols):
        changes[names[c]] = jsonval(cb[j])
        print(f"Change {names[c]}: {jsonval(base[c])} -> {jsonval(cb[j])}")
    print(f"Predicted cost after change: {p:.4f} (median {median:.4f})")
    print("Note: predictions come from a model fitted to the data, so they are estimates.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
