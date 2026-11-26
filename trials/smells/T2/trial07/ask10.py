import sys
import json
import random

from ask1 import load, GOALS
from ask2 import to_num, is_missing
from ask7 import rank_rows


def row_value(rows, k, gidx):
    t = 0.0
    for j in gidx:
        v = rows[k][j] if j < len(rows[k]) else "?"
        if is_missing(v):
            continue
        x = to_num(v)
        if x is not None:
            t += x
    return t


def analyse(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    gidx = [idx[g] for g in GOALS if g in idx]
    n = len(rows)
    if n == 0:
        print("No rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    picks, _ = rank_rows(path, 12)
    picks = picks[:12]
    pick = max(picks, key=lambda k: (row_value(rows, k, gidx), -picks.index(k)))
    pv = row_value(rows, pick, gidx)

    rng = random.Random(12345)
    rnd = rng.sample(range(n), min(12, n))
    rpick = max(rnd, key=lambda k: (row_value(rows, k, gidx), -rnd.index(k)))
    rv = row_value(rows, rpick, gidx)

    bpick = max(range(n), key=lambda k: (row_value(rows, k, gidx), -k))
    bv = row_value(rows, bpick, gidx)

    vals = {"picker": pv, "random": rv, "best": bv}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {name: distinct.index(v) for name, v in vals.items()}

    print("Picker: reviewed 12 methods %s; best of them is row %d with smell score %g"
          % (picks, pick, pv))
    print("Random: 12 random methods %s; best of them is row %d with smell score %g"
          % (rnd, rpick, rv))
    print("Best in whole codebase: row %d with smell score %g" % (bpick, bv))
    print("(smell score = Is_LM+ plus Is_FE+; ties share a rank, 0 is best)")
    print("Ranks: " + ", ".join("%s=%d" % (k, v) for k, v in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
