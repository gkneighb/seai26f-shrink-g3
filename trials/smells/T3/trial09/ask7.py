import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tonum(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def zs(c):
    c = np.where(np.isnan(c), np.nanmedian(c) if not np.all(np.isnan(c)) else 0, c)
    s = c.std()
    return (c - c.mean()) / (s if s > 0 else 1)


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        allowed = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    gset = set(goals)
    feats = [i for i, h in enumerate(header) if i not in gset and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[tonum(r[i]) if i < len(r) else np.nan for i in feats] for r in rows])
    Z = np.column_stack([zs(X[:, j]) for j in range(X.shape[1])])
    names = [header[i] for i in feats]
    idx = {n: k for k, n in enumerate(names)}

    def col(n):
        return Z[:, idx[n]] if n in idx else np.zeros(len(rows))

    lm = col("LOC_method") + col("CYCLO_method") + col("MAXNESTING_method") + col("NOLV_method") + col("CC_method")
    fe = col("ATFD_method") + col("FDP_method") + col("CFNAMM_method") + col("CINT_method") - col("LAA_method")
    heur = lm + fe
    n = len(rows)
    cand = list(range(n)) if allowed is None else [a for a in allowed if 0 <= a < n]

    def gval(i):
        return sum(tonum(rows[i][g]) for g in goals)

    labelled = {}

    def label(lst):
        for i in lst:
            if i not in labelled and len(labelled) < 12:
                labelled[i] = gval(i)

    order = sorted(cand, key=lambda i: -heur[i])
    first = []
    for lst in (sorted(cand, key=lambda i: -lm[i])[:2], sorted(cand, key=lambda i: -fe[i])[:2], order[:2]):
        for i in lst:
            if i not in first:
                first.append(i)
    label(first)

    def predict():
        score = heur.copy()
        ids = list(labelled)
        y = np.array([labelled[i] > 0 for i in ids])
        if 0 < y.sum() < len(y):
            from sklearn.linear_model import LogisticRegression
            m = LogisticRegression(C=0.3, max_iter=1000).fit(Z[ids], y)
            p = m.decision_function(Z)
            score = zs(p) + 0.5 * zs(heur)
        return score

    score = predict()
    rest = [i for i in sorted(cand, key=lambda i: -score[i]) if i not in labelled]
    label(rest[:3])
    score = predict()
    rest = [i for i in sorted(cand, key=lambda i: -score[i]) if i not in labelled]
    label(rest[:12 - len(labelled)])

    known = sorted([i for i in labelled if labelled[i] > 0], key=lambda i: (-labelled[i], -score[i]))
    others = [i for i in sorted(cand, key=lambda i: -score[i]) if i not in labelled]
    picks = (known + others)[:12]

    print("Recommended methods to deep-review (best first):")
    for i in picks:
        tag = "confirmed smelly" if i in labelled and labelled[i] > 0 else "predicted"
        print(f"row {i}: {tag}")
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
