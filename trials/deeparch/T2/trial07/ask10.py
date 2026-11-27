import sys
import json
import random

from ask1 import load, to_num
from ask2 import build
from ask7 import choose


def dense_ranks(vals, tol=1e-9):
    order = sorted(vals.items(), key=lambda t: t[1])
    ranks = {}
    r = -1
    last = None
    for k, v in order:
        if last is None or abs(v - last) > tol * max(1.0, abs(last)):
            r += 1
            last = v
        ranks[k] = r
    return ranks


def compare(path):
    header, rows, gi, fidx = build(path)
    bill = {}
    for i, r in enumerate(rows):
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            bill[i] = y
    if not bill:
        print("No bills in data.")
        return None
    labelled, top = choose(path)
    picks = [i for _, i, _ in top]
    valid_picks = [i for i in picks if i in bill]
    if not valid_picks:
        valid_picks = list(bill)[:1]
    pick = min(valid_picks, key=lambda i: (bill[i], i))
    # the picker's recommended first choice by its own ranking
    pick = valid_picks[0] if valid_picks and picks and picks[0] in bill else pick
    pick_best = min(valid_picks, key=lambda i: (bill[i], i))

    rng = random.Random(12345)
    pool = list(bill)
    rnd = rng.sample(pool, min(12, len(pool)))
    rnd_best = min(rnd, key=lambda i: bill[i])
    true_best = min(bill, key=lambda i: (bill[i], i))

    vals = {"picker": bill[pick_best], "random": bill[rnd_best], "best": bill[true_best]}
    ranks = dense_ranks(vals)

    pm = sum(bill[i] for i in valid_picks) / len(valid_picks)
    rm = sum(bill[i] for i in rnd) / len(rnd)
    print(f"Picker looked at {len(labelled)} rows; recommended twelve: {picks}")
    print(f"  cheapest of picker's twelve: row {pick_best}, bill {bill[pick_best]:.4f}; mean of twelve {pm:.4f}")
    print(f"Random twelve: {rnd}")
    print(f"  cheapest of random twelve: row {rnd_best}, bill {bill[rnd_best]:.4f}; mean of twelve {rm:.4f}")
    print(f"Cheapest config in the data: row {true_best}, bill {bill[true_best]:.4f}")
    print(f"Ranks (0 = best): {ranks}")
    return ranks, pick_best


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    res = compare(sys.argv[1])
    if res is None:
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    ranks, pick = res
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
