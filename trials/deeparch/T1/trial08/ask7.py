import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def fit_additive(X, y, ncols, lam=1.0, iters=10):
    mean = sum(y) / len(y)
    eff = [dict() for _ in range(ncols)]
    for _ in range(iters):
        for c in range(ncols):
            sums, cnt = {}, {}
            for xi, yi in zip(X, y):
                pred = mean + sum(eff[k].get(xi[k], 0.0) for k in range(ncols) if k != c)
                v = xi[c]
                sums[v] = sums.get(v, 0.0) + (yi - pred)
                cnt[v] = cnt.get(v, 0) + 1
            eff[c] = {v: sums[v] / (cnt[v] + lam) for v in sums}
    return mean, eff


def predict(model, x, ncols):
    mean, eff = model
    return mean + sum(eff[c].get(x[c], 0.0) for c in range(ncols))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = len(header) - 1
    feat = list(range(goal_idx))
    nc = len(feat)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(rows)]
    X = {i: [rows[i][c] for c in feat] for i in cand}

    def ham(a, b):
        return sum(1 for p, q in zip(X[a], X[b]) if p != q)

    labelled = {}

    def label(i):
        try:
            v = float(rows[i][goal_idx])
        except (ValueError, IndexError):
            v = float("inf")
        labelled[i] = v

    # initial diverse sample (farthest point)
    n_init = min(6, len(cand))
    chosen = [cand[len(cand) // 2]]
    while len(chosen) < n_init:
        best, bd = None, -1
        for i in cand:
            if i in chosen:
                continue
            d = min(ham(i, j) for j in chosen)
            if d > bd:
                best, bd = i, d
        chosen.append(best)
    for i in chosen:
        label(i)

    while len(labelled) < min(12, len(cand)):
        known = [i for i in labelled if labelled[i] != float("inf")]
        if len(known) < 2:
            rest = [i for i in cand if i not in labelled]
            label(rest[0])
            continue
        model = fit_additive([X[i] for i in known], [labelled[i] for i in known], nc)
        rest = [i for i in cand if i not in labelled]
        nxt = min(rest, key=lambda i: predict(model, X[i], nc))
        label(nxt)

    known = [i for i in labelled if labelled[i] != float("inf")]
    model = fit_additive([X[i] for i in known], [labelled[i] for i in known], nc)
    score = {}
    for i in cand:
        score[i] = labelled[i] if i in labelled else predict(model, X[i], nc)
    picks = sorted(cand, key=lambda i: score[i])[:12]

    print("Recommended twelve runs (row numbers, cheapest expected first):")
    for i in picks:
        tag = "measured" if i in labelled else "predicted"
        print(f"  row {i}: {tag} bill {score[i]:.4f}")
    best = picks[0]
    print(f"Cheapest setup found: row {best}")
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
