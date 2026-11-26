import json
import random
import sys

from ask1 import load, to_num
from ask7 import run, N_PICK


def bills_of(header, rows):
    goal = header.index("Aws-theano-")
    out = {}
    for i, r in enumerate(rows):
        v = to_num(r[goal]) if goal < len(r) else None
        if v is not None:
            out[i] = v
    return out


def dense_ranks(vals, tol=1e-9):
    order = sorted(set(vals.values()))
    groups = []
    for v in order:
        if groups and abs(v - groups[-1]) <= tol * max(1.0, abs(v)):
            continue
        groups.append(v)
    ranks = {}
    for k, v in vals.items():
        for gi, g in enumerate(groups):
            if abs(v - g) <= tol * max(1.0, abs(g)):
                ranks[k] = gi
                break
    return ranks


def main():
    header, rows = load(sys.argv[1])
    bills = bills_of(header, rows)
    res = run(header, rows)
    if len(res) < 3 or not bills:
        print("Not enough data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": 0}))
        return
    labelled, picks, known = res

    pick = None
    for i in picks:
        if i in bills:
            pick = i
            break
    if pick is None:
        pick = picks[0]
    pick_bill = bills.get(pick, float("inf"))

    rng = random.Random(2024)
    rand_rows = rng.sample(range(len(rows)), min(N_PICK, len(rows)))
    rand_vals = [bills[i] for i in rand_rows if i in bills]
    rand_best = min(rand_vals) if rand_vals else float("inf")

    best_row = min(bills, key=bills.get)
    best_bill = bills[best_row]

    print(f"Picker's twelve: {picks}")
    pv = [bills[i] for i in picks if i in bills]
    print(f"  chosen row {pick}, bill {pick_bill:.4g}; "
          f"best of its twelve {min(pv):.4g}" if pv else f"  chosen row {pick}")
    print(f"Random twelve: {rand_rows}; cheapest bill among them {rand_best:.4g}")
    print(f"Cheapest ever seen: row {best_row}, bill {best_bill:.4g}")

    ranks = dense_ranks({"picker": pick_bill, "random": rand_best, "best": best_bill})
    print(f"Ranks (0 is best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
