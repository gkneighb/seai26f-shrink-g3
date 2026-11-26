import sys
import csv
import json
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


class Scorer:
    def __init__(self, X, Y):
        self.models = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            if len(set(y)) < 2:
                self.models.append(("const", float(y[0])))
            else:
                m = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                           random_state=0, n_jobs=-1)
                m.fit(X, y)
                self.models.append(("rf", m))

    def probs(self, X):
        out = []
        for kind, m in self.models:
            if kind == "const":
                out.append(np.full(len(X), m))
            else:
                p = m.predict_proba(X)
                cls = list(m.classes_)
                out.append(p[:, cls.index(1)] if 1 in cls else np.zeros(len(X)))
        return np.array(out).T

    def score(self, X):
        return self.probs(X).max(axis=1)


def fmt(v):
    v = float(v)
    return int(round(v)) if abs(v - round(v)) < 1e-9 else round(v, 4)


def main():
    path = sys.argv[1]
    ridx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    inputs = [i for i in range(len(header)) if i not in goals and i not in ignore]
    names = [header[i] for i in inputs]
    gl = [header[i] for i in goals]

    X = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in inputs] for r in rows])
    Y = np.array([[to_float(r[i]) for i in goals] for r in rows])
    Y = np.nan_to_num(Y, nan=0.0)
    Y = (Y > 0.5).astype(int)
    med = np.nanmedian(X, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    sc = Scorer(X, Y)
    x0 = X[ridx].copy()
    p0 = sc.probs(x0[None, :])[0]
    print(f"Row {ridx}: actual flags " + ", ".join(f"{g}={Y[ridx][k]}" for k, g in enumerate(gl)))
    print("Model flag probabilities: " + ", ".join(f"{g}={p0[k]:.2f}" for k, g in enumerate(gl)))
    if p0.max() < 0.5:
        print("Model already sees this method as un-flagged; no change recommended.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    std = X.std(axis=0)
    std[std == 0] = 1.0
    cands = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) > 15:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 15)))
        u = u[u != x0[j]]
        cands.append(u)

    def cost(x):
        return float((np.abs(x - x0) / std).sum())

    ok = lambda s: s < 0.5

    # single changes
    singles = []
    best = None
    for j, u in enumerate(cands):
        if len(u) == 0:
            continue
        M = np.tile(x0, (len(u), 1))
        M[:, j] = u
        s = sc.score(M)
        k = int(np.argmin(s))
        singles.append((s[k], j, u[k]))
        for kk in range(len(u)):
            if ok(s[kk]):
                c = abs(u[kk] - x0[j]) / std[j]
                if best is None or c < best[0]:
                    best = (c, {j: u[kk]})
    final = None
    if best:
        final = best[1]
    else:
        singles.sort()
        top = [j for _, j, _ in singles[:12]]
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                ja, jb = top[a], top[b]
                ua, ub = cands[ja], cands[jb]
                M = np.tile(x0, (len(ua) * len(ub), 1))
                combos = [(p, q) for p in ua for q in ub]
                for r, (p, q) in enumerate(combos):
                    M[r, ja] = p
                    M[r, jb] = q
                s = sc.score(M)
                for r in np.where(s < 0.5)[0]:
                    c = (abs(combos[r][0] - x0[ja]) / std[ja] +
                         abs(combos[r][1] - x0[jb]) / std[jb])
                    if best is None or c < best[0]:
                        best = (c, {ja: combos[r][0], jb: combos[r][1]})
        if best:
            final = best[1]
    if final is None:
        # greedy
        x = x0.copy()
        for _ in range(15):
            bs, bj, bv = sc.score(x[None, :])[0], None, None
            for j, u in enumerate(cands):
                if len(u) == 0:
                    continue
                M = np.tile(x, (len(u), 1))
                M[:, j] = u
                s = sc.score(M)
                k = int(np.argmin(s))
                if s[k] < bs - 1e-9:
                    bs, bj, bv = s[k], j, u[k]
            if bj is None:
                break
            x[bj] = bv
            if ok(bs):
                break
        ch = {j: x[j] for j in range(len(x)) if x[j] != x0[j]}
        for j in list(ch):
            y = x.copy()
            y[j] = x0[j]
            if ok(sc.score(y[None, :])[0]):
                x = y
                del ch[j]
        final = ch

    x1 = x0.copy()
    for j, v in final.items():
        x1[j] = v
    p1 = sc.probs(x1[None, :])[0]
    changes = {}
    print("Smallest change found (per model):")
    for j, v in final.items():
        changes[names[j]] = fmt(v)
        print(f"  {names[j]}: {fmt(x0[j])} -> {fmt(v)}")
    if not final:
        print("  no change found that un-flags the method")
    print("After change, flag probabilities: " + ", ".join(f"{g}={p1[k]:.2f}" for k, g in enumerate(gl)))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
