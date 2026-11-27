import sys, json
from ezr import csv, some, srand
from ask7 import pick, fnum


def scores(path):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    gi = [i for i, n in enumerate(names) if n.endswith("+")]
    out = []
    for r in data:
        r = list(r) + ["?"] * (len(names) - len(r))
        out.append(sum(fnum(r[i]) for i in gi))
    return out


def rank_of(vals, key):
    higher = {v for v in vals.values() if v > vals[key]}
    return len(higher)


def main():
    path = sys.argv[1]
    only = None
    if len(sys.argv) > 2:
        only = [int(x) for a in sys.argv[2:] for x in a.replace(",", " ").split()]
    sc = scores(path)
    idx = list(range(len(sc))) if only is None else [r for r in only if 0 <= r < len(sc)]
    if not idx:
        print("No rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    cands = pick(path, idx)
    # label only these (at most 12) rows
    cands = cands[:12]
    chosen = max(cands, key=lambda r: (sc[r], -cands.index(r)))
    pv = sc[chosen]

    srand(1)
    trials = []
    for _ in range(30):
        s = some(idx, 12)
        trials.append(max(sc[r] for r in s))
    trials.sort()
    rv = trials[len(trials) // 2]
    bv = max(sc[r] for r in idx)
    best_row = max(idx, key=lambda r: (sc[r], -r))

    vals = {"picker": pv, "random": rv, "best": bv}
    ranks = {k: rank_of(vals, k) for k in vals}
    print("Smell score = Is_LM+ + Is_FE+ (0..2), higher is smellier.")
    print("Picker's 12 rows: %s" % cands)
    print("Picker's scores: %s; chosen row %d (score %s)" % ([sc[r] for r in cands], chosen, pv))
    print("Random 12 (median best-of-12 over 30 draws): %s" % rv)
    print("Worst offender in whole codebase: row %d (score %s)" % (best_row, bv))
    print("Ranks (0 = best, ties share): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
