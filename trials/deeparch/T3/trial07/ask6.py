import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def explain(header, rows, ia, ib):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import OneHotEncoder

    tcol = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != tcol and not h.endswith("X")]
    ra, rb = rows[ia], rows[ib]
    ya, yb = to_float(ra[tcol]), to_float(rb[tcol])

    train = [r for r in rows if to_float(r[tcol]) is not None]
    X = [[r[i].strip() for i in feats] for r in train]
    y = np.array([float(r[tcol]) for r in train])
    enc = OneHotEncoder(handle_unknown="ignore")
    Xe = enc.fit_transform(X)
    model = RandomForestRegressor(n_estimators=300, random_state=0,
                                  min_samples_leaf=2, n_jobs=-1)
    model.fit(Xe, y)

    def pred(v):
        return float(model.predict(enc.transform([v]))[0])

    va = [ra[i].strip() for i in feats]
    vb = [rb[i].strip() for i in feats]
    pa, pb = pred(va), pred(vb)

    if ya is not None and yb is not None:
        diff = yb - ya
    else:
        diff = pb - pa
    better = "a" if diff > 0 else "b"

    effects = []
    for k, i in enumerate(feats):
        if va[k] == vb[k]:
            continue
        a_sw = list(va); a_sw[k] = vb[k]
        b_sw = list(vb); b_sw[k] = va[k]
        e = 0.5 * ((pred(a_sw) - pa) + (pb - pred(b_sw)))  # effect on b - a
        effects.append((e, i))

    sign = 1 if diff > 0 else -1
    # effects that push the bill of the worse config up relative to the better
    aligned = [(abs(e), i) for e, i in effects if e * sign > 0]
    aligned.sort(reverse=True)
    total = sum(x for x, _ in aligned) or 1.0
    chosen, acc = [], 0.0
    for m, i in aligned:
        chosen.append(i)
        acc += m
        if len(chosen) >= 4 or acc / total >= 0.8:
            break
    if not chosen and effects:
        chosen = [max(effects, key=lambda t: abs(t[0]))[1]]

    return better, ya, yb, pa, pb, chosen, ra, rb


def main():
    path = sys.argv[1]
    header, rows = load(path)
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    better, ya, yb, pa, pb, chosen, ra, rb = explain(header, rows, ia, ib)

    print(f"Row a ({ia}): bill {ra[header.index('Aws-theano-')]} "
          f"(model estimate {pa:.4g})")
    print(f"Row b ({ib}): bill {rb[header.index('Aws-theano-')]} "
          f"(model estimate {pb:.4g})")
    print(f"Launch config {better}: it has the lower expected training bill.")
    print("Settings that differ and drive the cost gap (per a model fit on the data):")
    reasons = []
    for i in chosen:
        print(f"  {header[i]}: a={ra[i]}  b={rb[i]}")
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
