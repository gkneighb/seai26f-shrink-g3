import sys, json
import numpy as np
from ezr import csv


def fval(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return 0.0


def run(path, k=10, warm=20):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    gi = [i for i, n in enumerate(names) if n.endswith("+")]
    xi = [i for i, n in enumerate(names)
          if not n.endswith(("+", "-")) and not n.endswith("X")]
    n = len(data)
    X = np.zeros((n, len(xi)))
    S = np.zeros(n)
    preds = []
    flagged = []
    mx = np.ones(len(xi))
    for t, r in enumerate(data):
        r = list(r) + ["?"] * (len(names) - len(r))
        v = np.array([np.log1p(max(fval(r[i]), 0.0)) for i in xi])
        if t >= warm:
            sc = np.maximum(mx, 1e-9)
            d = np.abs(X[:t] - v) / sc
            dist = d.mean(axis=1)
            kk = min(k, t)
            idx = np.argpartition(dist, kk - 1)[:kk]
            p = float(S[idx].mean())
            cut = float(np.percentile(preds, 75)) if preds else 0.0
            if p > 0 and p >= cut:
                flagged.append(t)
            preds.append(p)
        else:
            preds.append(0.0)
        X[t] = v
        S[t] = sum(fval(r[i]) for i in gi)
        mx = np.maximum(mx, v) if t else np.maximum(v, 1e-9)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d likely worst offenders as they arrived:" % len(flagged))
    print(", ".join(str(r) for r in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
