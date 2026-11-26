import sys
import json
import random
from ask1 import load
from ask2 import to_float, GOAL
from ask7 import select


def known_goals(header, rows):
    goal = header.index(GOAL)
    ys = {}
    for n, r in enumerate(rows):
        if len(r) > goal:
            v = to_float(r[goal])
            if v is not None:
                ys[n] = v
    return ys


def dense_ranks(vals, tol=1e-12):
    distinct = []
    for v in sorted(vals.values()):
        if not distinct or v - distinct[-1] > tol:
            distinct.append(v)
    out = {}
    for k, v in vals.items():
        for i, d in enumerate(distinct):
            if abs(v - d) <= tol:
                out[k] = i
                break
    return out


def compare(header, rows, seed=0):
    ys = known_goals(header, rows)
    if not ys:
        return None
    looked, picks, scores = select(header, rows)
    cand = [n for n in picks if n in ys]
    if not cand:
        cand = [n for n in looked if n in ys] or [min(ys, key=ys.get)]
    pick = cand[0]
    rng = random.Random(seed)
    pool = sorted(ys)
    rand = rng.sample(pool, min(12, len(pool)))
    rand_best = min(rand, key=lambda n: ys[n])
    true_best = min(ys, key=lambda n: (ys[n], n))
    vals = {"picker": ys[pick], "random": ys[rand_best], "best": ys[true_best]}
    ranks = dense_ranks(vals)
    return pick, rand, rand_best, true_best, vals, ranks, picks


def main():
    header, rows = load(sys.argv[1])
    res = compare(header, rows)
    if res is None:
        print("No known bills.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, rand, rand_best, true_best, vals, ranks, picks = res
    print("Picker's twelve: " + ", ".join(map(str, picks)))
    print(f"Picker's choice: row {pick}, bill = {vals['picker']:.4f}")
    print("Twelve random rows: " + ", ".join(map(str, rand)))
    print(f"Best of random twelve: row {rand_best}, bill = {vals['random']:.4f}")
    print(f"Cheapest config ever seen: row {true_best}, bill = {vals['best']:.4f}")
    print(f"Ranks (0 = best, ties shared): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
