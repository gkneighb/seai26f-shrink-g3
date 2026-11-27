import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def is_num(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def encode(header, rows, feats):
    import numpy as np
    X = np.full((len(rows), len(feats)), np.nan)
    for j, c in enumerate(feats):
        vals = [r[c].strip() for r in rows]
        known = [v for v in vals if v != "?" and v != ""]
        if known and all(is_num(v) for v in known):
            for i, v in enumerate(vals):
                if v not in ("?", ""):
                    X[i, j] = float(v)
        else:
            cats = {v: k for k, v in enumerate(sorted(set(known)))}
            for i, v in enumerate(vals):
                if v in cats:
                    X[i, j] = cats[v]
        col = X[:, j]
        m = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        X[np.isnan(col), j] = m
    return X


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    X = encode(header, rows, feats)

    def gv(i):
        v = rows[i][goal].strip()
        return float(v) if is_num(v) else None

    ya, yb = gv(a), gv(b)
    known = [i for i in range(len(rows)) if gv(i) is not None]
    y = np.array([gv(i) for i in known])
    model = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=2)
    model.fit(X[known], y)

    if ya is not None and yb is not None:
        better = "a" if ya <= yb else "b"
    elif ya is not None:
        better = "a"
    elif yb is not None:
        better = "b"
    else:
        pa, pb = model.predict(X[[a, b]])
        better = "a" if pa <= pb else "b"
    w, l = (a, b) if better == "a" else (b, a)

    xw, xl = X[w].copy(), X[l].copy()
    base_w = model.predict([xw])[0]
    base_l = model.predict([xl])[0]
    contribs = []
    for j, c in enumerate(feats):
        if rows[a][c].strip() == rows[b][c].strip():
            continue
        t = xl.copy()
        t[j] = xw[j]
        d1 = base_l - model.predict([t])[0]
        t2 = xw.copy()
        t2[j] = xl[j]
        d2 = model.predict([t2])[0] - base_w
        contribs.append(((d1 + d2) / 2, c))
    contribs.sort(reverse=True)
    pos = [x for x in contribs if x[0] > 0][:3]
    if not pos:
        pos = sorted(contribs, key=lambda x: -abs(x[0]))[:3]

    print(f"Row {a} bill: {rows[a][goal]}; row {b} bill: {rows[b][goal]}")
    print(f"Launch row {a if better == 'a' else b} (option '{better}'): lower expected training bill.")
    print("Settings that drive the difference (model-estimated effect on the bill):")
    reasons = []
    for eff, c in pos:
        print(f"  {header[c]}: a={rows[a][c]} vs b={rows[b][c]} (estimated effect {eff:+.4g})")
        reasons.append({"column": header[c], "a": rows[a][c], "b": rows[b][c]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
