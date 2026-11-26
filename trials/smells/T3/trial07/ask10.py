import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[num(r[i]) for i in feats] for r in rows], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    G = np.array([[num(r[i]) for i in goals] for r in rows], float)
    sign = np.array([1 if header[i].endswith("+") else -1 for i in goals], float)
    G = np.nan_to_num(G, nan=0.0) * sign
    return X, G.sum(axis=1)


def dense_rank(score, value):
    return int(len(set(s for s in score if s > value)))


def picker(X, score, cand, budget=12, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    rng = random.Random(seed)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = (X - X.mean(axis=0)) / sd
    heur = Z.sum(axis=1)
    labeled = rng.sample(cand, min(4, len(cand)))
    while len(labeled) < min(budget, len(cand)):
        rest = [i for i in cand if i not in labeled]
        y = np.array([score[i] > 0 for i in labeled])
        if y.any() and not y.all():
            clf = RandomForestClassifier(n_estimators=100, random_state=seed)
            clf.fit(X[labeled], y)
            p = clf.predict_proba(X[rest])[:, 1] + 1e-6 * heur[rest]
            nxt = rest[int(np.argmax(p))]
        else:
            nxt = rest[int(np.argmax(heur[rest]))]
        labeled.append(nxt)
    best = max(labeled, key=lambda i: score[i])
    return best, labeled


def main():
    header, rows = load(sys.argv[1])
    X, score = build(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(rows)]
    pool = [score[i] for i in cand]
    pick, looked = picker(X, score, cand)
    rng = random.Random(1)
    rnd = rng.sample(cand, min(12, len(cand)))
    rnd_best = max(rnd, key=lambda i: score[i])
    top = max(cand, key=lambda i: score[i])
    r_pick = dense_rank(pool, score[pick])
    r_rnd = dense_rank(pool, score[rnd_best])
    r_best = dense_rank(pool, score[top])
    print(f"Rows considered: {len(cand)}; score = Is_LM+ plus Is_FE+ (0..2)")
    print(f"Picker looked at {len(looked)} rows, chose row {pick} (score {score[pick]:g}, rank {r_pick})")
    print(f"12 random rows: best is row {rnd_best} (score {score[rnd_best]:g}, rank {r_rnd})")
    print(f"Best in codebase: row {top} (score {score[top]:g}, rank {r_best})")
    print("RESULT " + json.dumps({"ranks": {"picker": r_pick, "random": r_rnd, "best": r_best},
                                  "pick": int(pick)}))


if __name__ == "__main__":
    main()
