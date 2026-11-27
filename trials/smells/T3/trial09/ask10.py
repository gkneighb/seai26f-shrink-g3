import sys, csv, json, random
import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]
HEUR = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
        "MAXNESTING_method", "NOLV_method", "CINT_method", "FANOUT_method",
        "CFNAMM_method", "NOAV_method"]


def num(s):
    try:
        return float(s)
    except Exception:
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def goal_scores(header, rows):
    idx = [header.index(g) for g in GOALS]
    out = []
    for row in rows:
        v = [num(row[i]) for i in idx]
        v = [0.0 if x != x else x for x in v]
        out.append(sum(v))
    return np.array(out)


def heuristic(header, rows):
    cols = [header.index(h) for h in HEUR if h in header]
    X = np.array([[num(r[c]) for c in cols] for r in rows], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = (X - X.mean(axis=0)) / sd
    return Z.sum(axis=1)


def rank_of(value, scores):
    return int(len(set(s for s in scores if s > value)))


def main(path):
    header, rows = load(path)
    n = len(rows)
    y = goal_scores(header, rows)
    h = heuristic(header, rows)
    k = min(12, n)
    looked = list(np.argsort(-h)[:k])
    pick = int(max(looked, key=lambda i: y[i]))
    rng = random.Random(0)
    rnd = rng.sample(range(n), k)
    rand_best = max(y[i] for i in rnd)
    best = y.max()
    ranks = {
        "picker": rank_of(y[pick], y),
        "random": rank_of(rand_best, y),
        "best": rank_of(best, y),
    }
    print(f"Rows: {n}; score = Is_LM+ plus Is_FE+ (max 2)")
    print(f"Picker (looked at {k} rows chosen by size/complexity/coupling heuristics): "
          f"row {pick}, score {y[pick]:.0f}, rank {ranks['picker']}")
    print(f"12 random methods: best score {rand_best:.0f}, rank {ranks['random']}; "
          f"mean score {np.mean([y[i] for i in rnd]):.2f}")
    print(f"Best in codebase: score {best:.0f}, rank {ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
