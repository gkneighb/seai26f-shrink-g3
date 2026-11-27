import sys, csv, json, random, statistics

FEATS = {"ATFD_method": 1, "LOC_method": 1, "CYCLO_method": 1, "MAXNESTING_method": 1,
         "NOLV_method": 1, "CFNAMM_method": 1, "LAA_method": -1}


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path, subset=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    idx = {h: i for i, h in enumerate(header)}
    keep = range(len(rows)) if not subset else [i for i in subset if 0 <= i < len(rows)]
    return idx, rows, list(keep)


def goal(row, idx):
    t = 0.0
    for g in ("Is_LM+", "Is_FE+"):
        v = num(row[idx[g]]) if g in idx and idx[g] < len(row) else None
        t += v or 0.0
    return t


def heuristic(rows, idx, keep):
    score = {i: 0.0 for i in keep}
    for name, sign in FEATS.items():
        if name not in idx:
            continue
        vals = {i: num(rows[i][idx[name]]) for i in keep}
        good = [v for v in vals.values() if v is not None]
        if len(good) < 2:
            continue
        m = statistics.mean(good)
        sd = statistics.pstdev(good) or 1.0
        for i, v in vals.items():
            if v is not None:
                score[i] += sign * (v - m) / sd
    return score


def rank_of(value, distinct):
    return distinct.index(value)


def main():
    path = sys.argv[1]
    subset = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    idx, rows, keep = load(path, subset)
    if not keep:
        print("No rows.")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}')
        return
    gs = {i: goal(rows[i], idx) for i in keep}

    h = heuristic(rows, idx, keep)
    cand = sorted(keep, key=lambda i: -h[i])[:12]
    pick = max(cand, key=lambda i: (gs[i], h[i]))

    rng = random.Random(0)
    rand = rng.sample(keep, min(12, len(keep)))
    rand_best = max(gs[i] for i in rand)
    best_val = max(gs.values())
    best_row = max(keep, key=lambda i: gs[i])

    distinct = sorted(set([gs[pick], rand_best, best_val]), reverse=True)
    ranks = {"picker": rank_of(gs[pick], distinct),
             "random": rank_of(rand_best, distinct),
             "best": rank_of(best_val, distinct)}

    print(f"Rows considered: {len(keep)}")
    print(f"Score = Is_LM+ + Is_FE+ (max 2). Smelly rows overall: {sum(1 for v in gs.values() if v > 0)}")
    print(f"Picker: inspected {len(cand)} rows chosen by a heuristic (high ATFD/LOC/CYCLO/nesting/NOLV/CFNAMM, low LAA); "
          f"picked row {pick} with score {gs[pick]:g}")
    print(f"Candidate scores: {[gs[i] for i in cand]}")
    print(f"Random 12: best score {rand_best:g}, mean {statistics.mean(gs[i] for i in rand):g}")
    print(f"Best in codebase: row {best_row} with score {best_val:g}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
