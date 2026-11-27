import sys
import json
import random
from ask1 import load
from ask2 import val, is_missing
from ask7 import heuristic


def truth(header, rows):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    out = []
    for r in rows:
        s = 0.0
        for g in goals:
            if g < len(r) and not is_missing(r[g]):
                s += val(r[g])
        out.append(s)
    return out


def compare(header, rows):
    t = truth(header, rows)
    n = len(rows)
    scores = heuristic(header, rows)
    scores.sort(key=lambda x: (-x[0], x[1]))
    picks = [k for _, k in scores[:12]]
    # look at goals of only these (at most 12) rows, choose the best
    pick = max(picks, key=lambda k: (t[k], -picks.index(k)))
    rng = random.Random(1)
    rnd = rng.sample(range(n), min(12, n))
    rpick = max(rnd, key=lambda k: (t[k], -k))
    best = max(range(n), key=lambda k: (t[k], -k))
    vals = {"picker": t[pick], "random": t[rpick], "best": t[best]}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    return pick, rpick, best, vals, ranks, picks, rnd


def main():
    header, rows = load(sys.argv[1])
    if not rows:
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, rpick, best, vals, ranks, picks, rnd = compare(header, rows)
    print(f"Picker's twelve (by size/complexity/coupling): {picks}")
    print(f"Random twelve: {rnd}")
    print(f"Picker's best of its twelve: row {pick}, smell flags={int(vals['picker'])}")
    print(f"Random twelve's best: row {rpick}, smell flags={int(vals['random'])}")
    print(f"Worst offender in the whole codebase: row {best}, smell flags={int(vals['best'])}")
    print("Rank 0 is best; equal results share a rank.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
