import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load
from ask2 import tofloat, build_features, guess
from ask4 import scores_of


def feature_map(header, rows):
    cols = [i for i, h in enumerate(header)
            if not h.endswith("X") and not h.endswith("-") and not h.endswith("+")]
    numeric = [i for i in cols if header[i][0].isupper()]
    symbolic = [i for i in cols if not header[i][0].isupper()]
    m = {}
    pos = 0
    for i in numeric:
        m[i] = [pos]
        pos += 1
    for i in symbolic:
        n = len({r[i] for r in rows if i < len(r) and r[i] != "?"})
        m[i] = list(range(pos, pos + n))
        pos += n
    return m


def cell(rows, k, c):
    return rows[k][c] if c < len(rows[k]) else "?"


def analyse(path, a, b):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    Y = [[tofloat(r[i]) if i < len(r) else None for i in goals] for r in rows]
    _, _, guessed = guess(path, [a, b])
    for k in (a, b):
        g = guessed.get(str(k), {})
        for j, gi in enumerate(goals):
            if Y[k][j] is None:
                Y[k][j] = g.get(header[gi], 0.0)
    costed = [k for k, y in enumerate(Y)
              if all(v is not None for v in y) and k not in (a, b)]
    allidx = costed + [a, b]
    S = scores_of([Y[k] for k in allidx])
    sa, sb = float(S[-2]), float(S[-1])
    better = "a" if sa <= sb else "b"
    g, w = (a, b) if better == "a" else (b, a)
    X = build_features(header, rows)
    fmap = feature_map(header, rows)
    model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
    model.fit(X[costed], S[:len(costed)])
    contribs = []
    for c, idxs in fmap.items():
        va, vb = cell(rows, a, c), cell(rows, b, c)
        if va == vb:
            continue
        xw = X[w].copy()
        xw[idxs] = X[g][idxs]
        xg = X[g].copy()
        xg[idxs] = X[w][idxs]
        p = model.predict(np.array([X[w], xw, X[g], xg]))
        d = ((p[0] - p[1]) + (p[3] - p[2])) / 2.0
        contribs.append((float(d), c))
    contribs.sort(key=lambda t: -t[0])
    chosen = [t for t in contribs if t[0] > 0][:4]
    if not chosen:
        chosen = contribs[:3]
    return header, rows, goals, Y, sa, sb, better, chosen


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows, goals, Y, sa, sb, better, chosen = analyse(path, a, b)
    print("Plan A = row %d, plan B = row %d." % (a, b))
    for name, k, s in (("A", a, sa), ("B", b, sb)):
        print("Plan %s goals: %s; combined distance to ideal %.4f (lower is better)"
              % (name, {header[g]: round(float(v), 4) for g, v in zip(goals, Y[k])}, s))
    if better == "a":
        print("The data support backing plan A: it is closer to the ideal across effort, months, defects and risk.")
    else:
        print("The data do NOT support plan A; plan B is closer to the ideal across effort, months, defects and risk.")
    print("Main differences accounting for the gap (estimated from a model of costed plans):")
    reasons = []
    for d, c in chosen:
        va, vb = cell(rows, a, c), cell(rows, b, c)
        print("  %s: plan A has %s, plan B has %s (estimated score effect %.4f)" % (header[c], va, vb, d))
        reasons.append({"column": header[c], "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
