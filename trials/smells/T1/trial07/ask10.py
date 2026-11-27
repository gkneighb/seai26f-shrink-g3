import csv
import json
import random
import sys


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def zscores(vals):
    ok = [v for v in vals if v is not None]
    if not ok:
        return [0.0] * len(vals)
    m = sum(ok) / len(ok)
    sd = (sum((v - m) ** 2 for v in ok) / len(ok)) ** 0.5 or 1.0
    return [0.0 if v is None else (v - m) / sd for v in vals]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+") and h[:1].isupper()]
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit() and 0 <= int(a) < len(rows)]
    else:
        cand = list(range(len(rows)))

    def val(i):
        t = 0.0
        for g in goals:
            v = num(rows[i][idx[g]]) if idx[g] < len(rows[i]) else None
            t += v if v is not None else 0.0
        return t

    # heuristic from non-goal columns
    feats = {"LOC_method": 1, "CYCLO_method": 1, "ATFD_method": 1, "MAXNESTING_method": 1,
             "NOLV_method": 1, "CINT_method": 1, "FANOUT_method": 1, "LAA_method": -1, "FDP_method": -1}
    score = [0.0] * len(cand)
    for name, sign in feats.items():
        if name in idx:
            col = [num(rows[i][idx[name]]) if idx[name] < len(rows[i]) else None for i in cand]
            z = zscores(col)
            for k in range(len(cand)):
                score[k] += sign * z[k]
    order = sorted(range(len(cand)), key=lambda k: -score[k])
    looked = [cand[k] for k in order[:12]]
    pick = max(looked, key=lambda i: (val(i), -looked.index(i)))

    rng = random.Random(0)
    rand = rng.sample(cand, min(12, len(cand)))
    rand_best = max(rand, key=val)
    best = max(cand, key=val)

    vals = {"picker": val(pick), "random": val(rand_best), "best": val(best)}
    distinct = set(vals.values())
    ranks = {k: sum(1 for d in distinct if d > v) for k, v in vals.items()}

    print("Goals summed per method:", ", ".join(goals))
    print(f"Rows considered: {len(cand)}")
    print(f"Picker looked at goals of {len(looked)} rows chosen by a smell heuristic; picked row {pick} (value {vals['picker']})")
    print(f"Best of 12 random rows: row {rand_best} (value {vals['random']})")
    print(f"Best row in codebase: row {best} (value {vals['best']})")
    print("Rank (0 = best):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
