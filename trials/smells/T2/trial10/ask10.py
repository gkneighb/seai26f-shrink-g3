import sys
import json
import random

from ask1 import load
from ask2 import to_num, GOALS
from ask7 import pick


def gval(r):
    s = 0.0
    for g in GOALS:
        v = to_num(r.get(g))
        if v:
            s += v
    return s


def candidates(rows):
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(rows):
                    sel.append(int(p))
        if sel:
            cand = sel
    return cand


def main():
    rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    cand = candidates(rows)
    picks, _ = pick(rows, cand, 12)
    # look at goals of the (at most 12) picked rows only
    chosen = max(picks, key=lambda i: gval(rows[i]))  # first max keeps heuristic order
    pv = gval(rows[chosen])

    rnd = random.Random(1)
    rs = rnd.sample(cand, min(12, len(cand)))
    rbest = max(rs, key=lambda i: gval(rows[i]))
    rv = gval(rows[rbest])

    bbest = max(cand, key=lambda i: gval(rows[i]))
    bv = gval(rows[bbest])

    vals = {"picker": pv, "random": rv, "best": bv}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    print("Comparison of the best smell score (Is_LM+ + Is_FE+) found by each approach:")
    print(f"  My picker (12 rows, goals of those 12 checked): best row {chosen}, score {pv:g}")
    print(f"  12 random rows: best row {rbest}, score {rv:g}")
    print(f"  Worst offender in the whole codebase: row {bbest}, score {bv:g}")
    print("Rank (0 is best, ties share a rank): " +
          ", ".join(f"{k}={v}" for k, v in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
