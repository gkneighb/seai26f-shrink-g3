import sys, json
import numpy as np
from ezr import csv


def num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return 0.0


def main(path, picks=None):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    xs = [i for i, s in enumerate(names) if not s.endswith(("+", "-", "X"))]
    ys = [i for i, s in enumerate(names) if s.endswith(("+", "-"))]
    n = len(rows)
    X = np.array([[num(r[i]) for i in xs] for r in rows], dtype=float) if n else np.zeros((0, 0))
    # d2h: gap to heaven (1 = smell is best); unknown goals -> nan
    D = np.full(n, np.nan)
    for j, r in enumerate(rows):
        g = [r[i] for i in ys]
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in g):
            continue
        D[j] = (sum((1 - v) ** 2 for v in g) / len(g)) ** 0.5

    flagged, preds = [], []
    k = 7
    s1 = np.zeros(X.shape[1]) if n else None
    s2 = np.zeros(X.shape[1]) if n else None
    known = []
    for i in range(n):
        pred = None
        if len(known) >= 10:
            h = np.array(known)
            m = i
            mu = s1 / m
            sd = np.sqrt(np.maximum(s2 / m - mu * mu, 0)) + 1e-9
            Z = (X[h] - mu) / sd
            z = (X[i] - mu) / sd
            d = np.sqrt(((Z - z) ** 2).sum(axis=1))
            kk = min(k, len(h))
            nb = np.argpartition(d, kk - 1)[:kk]
            w = 1.0 / (d[nb] + 0.1)
            pred = float((w * D[h][nb]).sum() / w.sum())
            if len(preds) >= 10:
                thr = np.percentile(preds, 25)
                if pred <= thr and pred < 0.999:
                    flagged.append(i)
            preds.append(pred)
        # row arrives; its goals now become history
        s1 += X[i]
        s2 += X[i] * X[i]
        if not np.isnan(D[i]):
            known.append(i)
    print("Flagged %d of %d arriving methods as likely worst offenders (rows: %s)" % (
        len(flagged), n, flagged[:50]))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
