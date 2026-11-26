import sys
import csv
import json
import statistics
from itertools import combinations, product


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def fit_additive(X, y, ncols, lam=2.0, iters=30):
    mu = sum(y) / len(y)
    eff = [dict() for _ in range(ncols)]
    for c in range(ncols):
        for x in X:
            eff[c][x[c]] = 0.0
    pred = [mu] * len(y)
    for _ in range(iters):
        for c in range(ncols):
            sums, cnt = {}, {}
            for i, x in enumerate(X):
                v = x[c]
                r = y[i] - (pred[i] - eff[c][v])
                sums[v] = sums.get(v, 0.0) + r - mu * 0  # residual incl. mu
                cnt[v] = cnt.get(v, 0) + 1
            new = {}
            for v in sums:
                # residual relative to mu
                new[v] = (sums[v] - mu * cnt[v]) / (cnt[v] + lam)
            for i, x in enumerate(X):
                pred[i] += new[x[c]] - eff[c][x[c]]
            eff[c] = new
    return mu, eff


def main():
    path = sys.argv[1]
    rown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
            break
    if goal is None:
        goal = len(header) - 1
    inputs = [i for i, h in enumerate(header)
              if i != goal and not h.endswith("X")]
    gvals = []
    for r in rows:
        try:
            gvals.append(float(r[goal]))
        except (ValueError, IndexError):
            gvals.append(None)
    valid = [v for v in gvals if v is not None]
    med = statistics.median(valid)
    cur = gvals[rown]
    print(f"Typical (median) {header[goal]}: {med:.4f}")
    print(f"Row {rown} {header[goal]}: {cur}")
    if cur is not None and cur <= med:
        print("This row is already at or under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    X, y = [], []
    for r, g in zip(rows, gvals):
        if g is None:
            continue
        X.append([r[i] for i in inputs])
        y.append(g)
    nc = len(inputs)
    mu, eff = fit_additive(X, y, nc)
    base = [rows[rown][i] for i in inputs]
    base_pred = mu + sum(eff[c].get(base[c], 0.0) for c in range(nc))
    options = []
    for c in range(nc):
        vals = [v for v in eff[c] if v != base[c]]
        options.append(vals)

    def delta(c, v):
        return eff[c][v] - eff[c].get(base[c], 0.0)

    best = None
    for k in range(1, 4):
        cands = []
        for cols in combinations(range(nc), k):
            for vs in product(*[options[c] for c in cols]):
                p = base_pred + sum(delta(c, v) for c, v in zip(cols, vs))
                cands.append((p, cols, vs))
        ok = [t for t in cands if t[0] < med]
        if ok:
            best = min(ok, key=lambda t: t[0])
            break
        if cands:
            b = min(cands, key=lambda t: t[0])
            if best is None or b[0] < best[0]:
                best = b
    changes = {}
    if best:
        p, cols, vs = best
        for c, v in zip(cols, vs):
            name = header[inputs[c]]
            if name[0].isupper():
                try:
                    changes[name] = float(v)
                    continue
                except ValueError:
                    pass
            changes[name] = v
        print(f"Recommended change ({len(cols)} knob(s)), model-predicted "
              f"{header[goal]}: {p:.4f}")
        for c, v in zip(cols, vs):
            print(f"  {header[inputs[c]]}: {base[c]} -> {v}")
        if p >= med:
            print("Warning: no small change was predicted to get under typical; "
                  "this is the best found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
