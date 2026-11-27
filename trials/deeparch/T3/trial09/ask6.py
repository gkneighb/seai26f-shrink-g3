import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def is_number_col(name):
    return name[:1].isupper()


def to_num(v):
    try:
        return float(v)
    except Exception:
        return None


def build_encoder(header, rows, feats):
    cats = {}
    for c in feats:
        cats[c] = sorted({rows[i][c] for i in range(len(rows))})

    def enc(row):
        x = []
        for c in feats:
            x.extend(1.0 if row[c] == v else 0.0 for v in cats[c])
        return x

    return enc, cats


def analyse(path, ia, ib):
    header, rows = load(path)
    gcol = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != gcol and not h.endswith("X")]
    ra, rb = rows[ia], rows[ib]
    ga, gb = to_num(ra[gcol]), to_num(rb[gcol])

    model = None
    enc = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        train = [r for r in rows if to_num(r[gcol]) is not None]
        enc, cats = build_encoder(header, rows, feats)
        X = np.array([enc(r) for r in train])
        y = np.array([to_num(r[gcol]) for r in train])
        model = RandomForestRegressor(n_estimators=200, random_state=0,
                                      min_samples_leaf=2).fit(X, y)
    except Exception:
        model = None

    def pred(r):
        return float(model.predict([enc(r)])[0])

    if ga is not None and gb is not None:
        better = "a" if ga <= gb else "b"
    elif model is not None:
        better = "a" if pred(ra) <= pred(rb) else "b"
    else:
        better = "a"

    diff = [c for c in feats if ra[c] != rb[c]]
    scores = {}
    if model is not None:
        pa, pb = pred(ra), pred(rb)
        for c in diff:
            # effect on cost of moving from the winner's value to the loser's value
            win, lose = (ra, rb) if better == "a" else (rb, ra)
            mod = list(win)
            mod[c] = lose[c]
            scores[c] = pred(mod) - pred(win)  # positive => winner's value is cheaper
    ordered = sorted(diff, key=lambda c: -scores.get(c, 0))
    chosen = [c for c in ordered if scores.get(c, 0) > 0][:3]
    if not chosen:
        chosen = ordered[:3]

    print("Comparison of row %d (a) and row %d (b), training bill (lower is better)" % (ia, ib))
    print("a: %s   b: %s" % (ra[gcol], rb[gcol]))
    print("Launch config %s." % better.upper())
    if model is not None:
        print("Model-estimated cost change from switching the winner's value to the loser's:")
    for c in chosen:
        s = scores.get(c)
        extra = "  (est. +%.4g cost if switched)" % s if s is not None else ""
        print("  %s: a=%s b=%s%s" % (header[c], ra[c], rb[c], extra))

    reasons = [{"column": header[c], "a": ra[c], "b": rb[c]} for c in chosen]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    analyse(path, ia, ib)


if __name__ == "__main__":
    main()
