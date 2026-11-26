import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    inputs = [i for i in range(len(header)) if i not in goals and i not in ignore]
    M = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in range(len(header))] for r in rows])
    return M, inputs, goals


def flagged(model, X):
    P = model.predict(X)
    return P.sum(axis=1) == 0


def flag_prob(model, X):
    pr = model.predict_proba(X)
    tot = np.zeros(len(X))
    for p, cl in zip(pr, model.classes_):
        cl = list(cl)
        if 1 in cl or 1.0 in cl:
            tot += p[:, cl.index(1)]
    return tot


def candidates(col, cur):
    u = np.unique(col)
    if len(u) > 25:
        u = np.unique(np.quantile(col, np.linspace(0, 1, 25)))
    u = np.append(u, [0.0])
    u = np.unique(u)
    return [v for v in u if v != cur]


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    M, inputs, goals = build(header, rows)
    X = M[:, inputs].copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    Y = np.nan_to_num(M[:, goals]).astype(int)
    names = [header[i] for i in inputs]

    model = RandomForestClassifier(n_estimators=150, random_state=0, n_jobs=-1)
    model.fit(X, Y)
    x0 = X[row].copy()
    print("Row %d actual flags: %s" % (row, dict(zip([header[g] for g in goals], Y[row].tolist()))))
    print("Model predicts flagged: %s" % bool(not flagged(model, x0[None])[0]))

    std = X.std(axis=0)
    std = np.where(std == 0, 1, std)
    cands = [candidates(X[:, j], x0[j]) for j in range(len(names))]

    def cost(ch):
        return sum(abs(v - x0[j]) / std[j] for j, v in ch.items())

    best = None
    # singles
    batch, meta = [], []
    for j in range(len(names)):
        for v in cands[j]:
            x = x0.copy()
            x[j] = v
            batch.append(x)
            meta.append({j: v})
    if batch:
        ok = flagged(model, np.array(batch))
        for m, o in zip(meta, ok):
            if o and (best is None or cost(m) < cost(best)):
                best = m
    # pairs
    if best is None:
        top = np.argsort(-model.feature_importances_)[:15]
        batch, meta = [], []
        for a, b in itertools.combinations(top, 2):
            for va in cands[a]:
                for vb in cands[b]:
                    x = x0.copy()
                    x[a] = va
                    x[b] = vb
                    batch.append(x)
                    meta.append({a: va, b: vb})
        if batch:
            ok = flagged(model, np.array(batch))
            for m, o in zip(meta, ok):
                if o and (best is None or cost(m) < cost(best)):
                    best = m
    # greedy
    if best is None:
        cur = x0.copy()
        ch = {}
        for _ in range(12):
            batch, meta = [], []
            for j in range(len(names)):
                for v in cands[j]:
                    x = cur.copy()
                    x[j] = v
                    batch.append(x)
                    meta.append((j, v))
            pr = flag_prob(model, np.array(batch))
            k = int(np.argmin(pr))
            j, v = meta[k]
            cur[j] = v
            ch[j] = v
            if flagged(model, cur[None])[0]:
                break
        best = ch

    changes = {}
    for j, v in best.items():
        v = float(v)
        if v == int(v):
            v = int(v)
        changes[names[j]] = v
        print("Change %s: %s -> %s" % (names[j], x0[j], v))
    xn = x0.copy()
    for j, v in best.items():
        xn[j] = v
    print("Model predicts un-flagged after change: %s" % bool(flagged(model, xn[None])[0]))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
