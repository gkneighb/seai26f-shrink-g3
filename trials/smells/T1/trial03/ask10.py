import csv
import json
import random
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def load(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
    return rows


def norm(rows, col):
    vals = [num(r.get(col)) for r in rows]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return [(v - lo) / span for v in vals]


def goal_scores(rows):
    return [num(r.get("Is_LM+")) + num(r.get("Is_FE+")) for r in rows]


def rank_of(value, scores):
    # dense rank: number of distinct scores strictly better; ties share a rank
    return len({s for s in scores if s > value})


def heuristics(rows):
    cols = {c: norm(rows, c) for c in
            ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
             "ATFD_method", "FDP_method", "LAA_method", "CINT_method"]}
    lm, fe = [], []
    for i in range(len(rows)):
        lm.append(cols["LOC_method"][i] + cols["CYCLO_method"][i]
                  + cols["MAXNESTING_method"][i] + cols["NOLV_method"][i])
        fe.append(cols["ATFD_method"][i] + cols["FDP_method"][i]
                  + (1 - cols["LAA_method"][i]) + cols["CINT_method"][i])
    return lm, fe


def pick(rows, pool, budget=12):
    sub = [rows[i] for i in pool]
    lm, fe = heuristics(sub)
    order_lm = sorted(range(len(sub)), key=lambda i: -lm[i])
    order_fe = sorted(range(len(sub)), key=lambda i: -fe[i])
    chosen = []
    for a, b in zip(order_lm, order_fe):
        for x in (a, b):
            if x not in chosen and len(chosen) < budget:
                chosen.append(x)
        if len(chosen) >= budget:
            break
    looked = [pool[i] for i in chosen]
    gs = goal_scores(rows)
    best = max(looked, key=lambda i: (gs[i], -i))
    return best, looked


def main():
    path = sys.argv[1]
    rows = load(path)
    pool = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [i for i in sel if 0 <= i < len(rows)]
        if sel:
            pool = sel
    gs = goal_scores(rows)
    pool_scores = [gs[i] for i in pool]

    p, looked = pick(rows, pool)
    rng = random.Random(0)
    rand = rng.sample(pool, min(12, len(pool)))
    rand_best = max(rand, key=lambda i: gs[i])

    ranks = {
        "picker": rank_of(gs[p], pool_scores),
        "random": rank_of(gs[rand_best], pool_scores),
        "best": rank_of(max(pool_scores), pool_scores),
    }
    print(f"Rows considered: {len(pool)}")
    print(f"Score = Is_LM+ + Is_FE+ (max 2). Best in codebase: {max(pool_scores)}")
    print(f"Picker looked at rows {looked}; chose row {p} with score {gs[p]} (rank {ranks['picker']})")
    print(f"Random 12 rows {rand}; best score {gs[rand_best]} (rank {ranks['random']})")
    print(f"Random: {sum(gs[i] for i in rand)/len(rand):.2f} avg smell score; "
          f"picker's 12: {sum(gs[i] for i in looked)/len(looked):.2f}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": p}))


if __name__ == "__main__":
    main()
