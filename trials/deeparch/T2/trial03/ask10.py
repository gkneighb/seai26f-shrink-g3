import json
import random
import sys

from ask1 import load
from ask2 import to_float
from ask7 import run, parse_subset, GOAL, BUDGET


def bill(rows, gi, i):
    s = rows[i][gi].strip() if gi < len(rows[i]) else "?"
    if s in ("?", ""):
        return None
    return to_float(s)


def ranks_of(vals):
    distinct = sorted(set(v for v in vals.values() if v is not None))
    return {k: (distinct.index(v) if v is not None else len(distinct))
            for k, v in vals.items()}


def main(argv):
    subset = parse_subset(argv[2:])
    header, rows = load(argv[1])
    gi = header.index(GOAL)
    cand = [i for i in range(len(rows)) if subset is None or i in subset]
    known = [i for i in cand if bill(rows, gi, i) is not None]
    if not known:
        print("No known bills to compare.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": cand[0] if cand else 0}))
        return

    out = run(argv[1], subset)
    labelled, picks = out[0], out[1]
    lk = [i for i in labelled if bill(rows, gi, i) is not None]
    if lk:
        pick = min(lk, key=lambda i: (bill(rows, gi, i), i))
    else:
        pick = picks[0] if picks else known[0]
    pv = bill(rows, gi, pick)

    rng = random.Random(0)
    rnd = rng.sample(known, min(BUDGET, len(known)))
    rbest = min(rnd, key=lambda i: (bill(rows, gi, i), i))
    rv = bill(rows, gi, rbest)

    best = min(known, key=lambda i: (bill(rows, gi, i), i))
    bv = bill(rows, gi, best)

    print(f"Picker (looked at {len(labelled)} rows): chose row {pick}, bill {pv:.6g}")
    print(f"Random 12 rows: cheapest is row {rbest}, bill {rv:.6g}")
    print(f"Cheapest config in the data: row {best}, bill {bv:.6g}")
    r = ranks_of({"picker": pv, "random": rv, "best": bv})
    if r["picker"] < r["random"]:
        print("The picker beat the random sample.")
    elif r["picker"] == r["random"]:
        print("The picker and the random sample are tied.")
    else:
        print("The random sample beat the picker.")
    print("RESULT " + json.dumps({"ranks": r, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv)
