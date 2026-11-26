import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tonum(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def prepare(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    inputs = [i for i in range(len(header)) if i not in goals and i not in ignore]
    X = np.array([[tonum(r[i]) for i in inputs] for r in rows], dtype=float)
    Y = np.array([[tonum(r[i]) for i in goals] for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X, Y, [header[i] for i in inputs], [header[i] for i in goals]


class Judge:
    def __init__(self, X, Y):
        self.models = []
        for j in range(Y.shape[1]):
            y = (np.nan_to_num(Y[:, j]) > 0.5).astype(int)
            if y.min() == y.max():
                self.models.append(("const", y[0]))
            else:
                m = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1,
                                           min_samples_leaf=2)
                m.fit(X, y)
                self.models.append(("rf", m))

    def probs(self, X):
        out = []
        for kind, m in self.models:
            if kind == "const":
                out.append(np.full(len(X), float(m)))
            else:
                p = m.predict_proba(X)
                cls = list(m.classes_)
                out.append(p[:, cls.index(1)] if 1 in cls else np.zeros(len(X)))
        return np.array(out).T

    def importance(self, n):
        imp = np.zeros(n)
        for kind, m in self.models:
            if kind == "rf":
                imp += m.feature_importances_
        return imp


def candidates(col, cur):
    u = np.unique(col)
    if len(u) > 30:
        u = np.unique(np.quantile(col, np.linspace(0, 1, 31)))
        u = np.unique(np.round(u))
    u = np.unique(np.append(u, 0))
    return [v for v in u if v != cur]


def flagged_ok(p):
    return np.all(p < 0.5, axis=1)


def search(X, judge, x0):
    n = X.shape[1]
    rng = np.where(X.max(0) - X.min(0) == 0, 1, X.max(0) - X.min(0))
    cands = [candidates(X[:, j], x0[j]) for j in range(n)]

    # single feature
    best = None
    for j in range(n):
        if not cands[j]:
            continue
        M = np.tile(x0, (len(cands[j]), 1))
        M[:, j] = cands[j]
        ok = flagged_ok(judge.probs(M))
        for k in np.where(ok)[0]:
            c = abs(cands[j][k] - x0[j]) / rng[j]
            if best is None or c < best[0]:
                best = (c, {j: cands[j][k]})
    if best:
        return best[1]

    # pairs among top features
    imp = judge.importance(n)
    top = list(np.argsort(-imp)[:8])
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            ja, jb = top[a], top[b]
            ca, cb = cands[ja][:], cands[jb][:]
            if len(ca) > 15:
                ca = [ca[i] for i in np.linspace(0, len(ca) - 1, 15).astype(int)]
            if len(cb) > 15:
                cb = [cb[i] for i in np.linspace(0, len(cb) - 1, 15).astype(int)]
            combos = [(u, v) for u in ca for v in cb]
            if not combos:
                continue
            M = np.tile(x0, (len(combos), 1))
            M[:, ja] = [c[0] for c in combos]
            M[:, jb] = [c[1] for c in combos]
            ok = flagged_ok(judge.probs(M))
            for k in np.where(ok)[0]:
                c = (abs(combos[k][0] - x0[ja]) / rng[ja] + abs(combos[k][1] - x0[jb]) / rng[jb])
                if best is None or c < best[0]:
                    best = (c, {ja: combos[k][0], jb: combos[k][1]})
    if best:
        return best[1]

    # greedy fallback
    x = x0.copy()
    changes = {}
    for _ in range(15):
        cur = judge.probs(x[None, :])[0].sum()
        bs = None
        for j in range(n):
            if not cands[j]:
                continue
            M = np.tile(x, (len(cands[j]), 1))
            M[:, j] = cands[j]
            P = judge.probs(M).sum(1)
            for k in range(len(cands[j])):
                gain = cur - P[k]
                cost = abs(cands[j][k] - x[j]) / rng[j] + 1e-6
                sc = gain / cost
                if gain > 0 and (bs is None or sc > bs[0]):
                    bs = (sc, j, cands[j][k])
        if bs is None:
            break
        x[bs[1]] = bs[2]
        changes[bs[1]] = bs[2]
        if flagged_ok(judge.probs(x[None, :]))[0]:
            break
    return changes


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    X, Y, inputs, goals = prepare(header, rows)
    judge = Judge(X, Y)
    x0 = X[row].copy()
    p0 = judge.probs(x0[None, :])[0]
    print("Row %d: predicted smell probabilities: %s" %
          (row, ", ".join("%s=%.2f" % (g, p) for g, p in zip(goals, p0))))
    actual = Y[row]
    print("Actual labels:", ", ".join("%s=%g" % (g, a) for g, a in zip(goals, actual)))
    out = {}
    if np.all(p0 < 0.5):
        print("Model already predicts no smell; no change recommended.")
    else:
        ch = search(X, judge, x0)
        xn = x0.copy()
        for j, v in ch.items():
            xn[j] = v
            val = int(v) if float(v).is_integer() else float(v)
            out[inputs[j]] = val
            print("Change %s from %g to %g" % (inputs[j], x0[j], v))
        p1 = judge.probs(xn[None, :])[0]
        print("After change, probabilities: %s" %
              ", ".join("%s=%.2f" % (g, p) for g, p in zip(goals, p1)))
        if not out:
            print("No change found that un-flags this method.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
