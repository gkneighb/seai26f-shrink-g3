import sys, csv, random, json
import numpy as np


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if h[0].isupper() and not h.endswith(("X", "-", "+"))]
    gv, fv, idx = [], [], []
    for n, r in enumerate(rows):
        if only is not None and n not in only:
            continue
        try:
            g = [float(r[i]) for i in goals]
        except ValueError:
            continue
        f = []
        for i in feats:
            try:
                f.append(float(r[i]))
            except ValueError:
                f.append(np.nan)
        gv.append(g); fv.append(f); idx.append(n)
    return header, goals, np.array(gv), np.array(fv), idx


def norm(a):
    lo, hi = np.nanmin(a, axis=0), np.nanmax(a, axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    return (a - lo) / span


def pick_spread(F, k, rng):
    X = norm(F)
    X = np.where(np.isnan(X), 0.5, X)
    chosen = [rng.randrange(len(X))]
    d = np.linalg.norm(X - X[chosen[0]], axis=1)
    while len(chosen) < min(k, len(X)):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(X - X[j], axis=1))
    return chosen


def rank_all(named, tol):
    order = sorted(named, key=lambda kv: kv[1])
    ranks = {}
    r = 0
    start = order[0][1]
    for i, (k, v) in enumerate(order):
        if i > 0 and v - start > tol:
            r += 1
            start = v
        ranks[k] = r
    return ranks


def main():
    path = sys.argv[1]
    only = None
    if len(sys.argv) > 2:
        only = set(int(x) for x in sys.argv[2:] if x.strip().lstrip("-").isdigit())
    header, goals, G, F, idx = load(path, only)
    names = [header[i] for i in goals]
    N = norm(G)
    score = np.sqrt((N ** 2).sum(axis=1) / N.shape[1])  # 0 is ideal, lower better

    rng = random.Random(1)
    cand = pick_spread(F, 12, rng)
    p = min(cand, key=lambda i: score[i])

    rr = random.Random(2)
    rand = rr.sample(range(len(idx)), min(12, len(idx)))
    r = min(rand, key=lambda i: score[i])

    b = int(np.argmin(score))

    tol = 0.02
    ranks = rank_all([("picker", score[p]), ("random", score[r]), ("best", score[b])], tol)

    print("Score = RMS of min-max normalised goals (%s); 0 is ideal, lower is better." % ", ".join(names))
    print("Candidate rows: %d. Picker and random each looked at 12 rows." % len(idx))
    for label, i in (("picker", p), ("random", r), ("best", b)):
        vals = ", ".join("%s=%g" % (n, v) for n, v in zip(names, G[i]))
        print("%-7s row %-5d score %.4f  %s  rank %d" % (label, idx[i], score[i], vals, ranks[label]))
    print("Scores within %.2f are treated as indistinguishable (same rank)." % tol)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": idx[p]}))


if __name__ == "__main__":
    main()
