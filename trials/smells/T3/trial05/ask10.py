import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def score_goals(header, rows):
    gi = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    s = np.zeros(len(rows))
    for k, r in enumerate(rows):
        t = 0.0
        for i in gi:
            v = num(r[i]) if i < len(r) else np.nan
            if not np.isnan(v):
                t += v
        s[k] = t
    return s


def heuristic(header, rows):
    names = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
             "MAXNESTING_method", "NOLV_method", "CINT_method",
             "CFNAMM_method", "FANOUT_method", "CDISP_method"]
    n = len(rows)
    h = np.zeros(n)
    for nm in names:
        if nm not in header:
            continue
        i = header.index(nm)
        col = np.array([num(r[i]) if i < len(r) else np.nan for r in rows])
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0
        col = np.where(np.isnan(col), med, col)
        rk = col.argsort().argsort() / max(n - 1, 1)
        h += rk
    return h


def rank_of(values):
    distinct = sorted(set(values), reverse=True)
    return {v: i for i, v in enumerate(distinct)}


def main():
    header, rows = load(sys.argv[1])
    n = len(rows)
    goals = score_goals(header, rows)
    h = heuristic(header, rows)
    order = np.argsort(-h, kind="stable")[:min(12, n)]
    pick = int(max(order, key=lambda k: (goals[k], -list(order).index(k))))
    rng = np.random.default_rng(0)
    rnd = rng.choice(n, size=min(12, n), replace=False)
    pv = goals[pick]
    rv = goals[rnd].max()
    bv = goals.max()
    rk = rank_of([pv, rv, bv])
    print(f"Rows: {n}. Score = Is_LM+ + Is_FE+ (max 2).")
    print(f"Picker (12 looks, heuristic-guided): row {pick}, score {pv:g}")
    print(f"Random 12 (best of them): score {rv:g}")
    print(f"Best in codebase: score {bv:g}")
    print("RESULT " + json.dumps({"ranks": {"picker": rk[pv], "random": rk[rv], "best": rk[bv]},
                                  "pick": pick}))


if __name__ == "__main__":
    main()
