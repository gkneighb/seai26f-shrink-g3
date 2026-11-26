import sys
import json

from ask1 import load, to_num
from ask2 import num


def fit(X, g):
    n = len(X)
    d = len(X[0]) if n else 0
    los, his = [], []
    for j in range(d):
        col = [x[j] for x in X]
        lo, hi = min(col), max(col)
        los.append(lo)
        his.append(hi if hi > lo else lo + 1)
    mg = sum(g) / n
    vg = sum((v - mg) ** 2 for v in g)
    w = []
    for j in range(d):
        xs = [(x[j] - los[j]) / (his[j] - los[j]) for x in X]
        mx = sum(xs) / n
        vx = sum((v - mx) ** 2 for v in xs)
        cov = sum((a - mx) * (b - mg) for a, b in zip(xs, g))
        w.append(cov / (vx * vg) ** 0.5 if vx > 0 and vg > 0 else 0.0)
    return los, his, w


def score(model, x):
    los, his, w = model
    return sum(w[j] * (x[j] - los[j]) / (his[j] - los[j]) for j in range(len(w)))


def run(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    X, G = [], []
    model = None
    thr = None
    flagged = []
    for k, r in enumerate(rows):
        x = []
        for i in feats:
            v = num(r[i]) if i < len(r) else None
            x.append(v if v is not None else 0.0)
        if model is not None:
            s = score(model, x)
            if thr is not None and s > thr:
                flagged.append(k)
        gv = 0.0
        for i in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v:
                gv += v
        X.append(x)
        G.append(gv)
        n = len(X)
        if n >= 8 and (model is None or n % 10 == 0):
            if any(G) and feats:
                model = fit(X, G)
                sc = sorted(score(model, xx) for xx in X)
                thr = sc[min(n - 1, int(0.75 * n))]
            else:
                model, thr = None, None
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders:")
    print(", ".join(str(k) for k in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
