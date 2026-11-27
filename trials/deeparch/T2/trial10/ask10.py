import sys
import io
import json
import random
import contextlib

from ask1 import load, parse_goal
import ask7


def run_picker(path):
    old = sys.argv
    sys.argv = ["ask7.py", path]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ask7.main()
    finally:
        sys.argv = old
    res = None
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[len("RESULT "):])
    return res or {"labelled": [], "picks": []}


def dense_ranks(vals, tol):
    order = sorted(vals.items(), key=lambda t: t[1])
    ranks = {}
    r = -1
    last = None
    for k, v in order:
        if last is None or v - last > tol:
            r += 1
            last = v
        ranks[k] = r
    return ranks


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = dict(parse_goal(header, rows))
    if not goals:
        print("No valid bills.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return

    res = run_picker(path)
    picks = res.get("picks", [])
    pick = None
    for p in picks:
        if p in goals:
            pick = p
            break
    if pick is None:
        pick = picks[0] if picks else min(goals, key=lambda i: goals[i])
    pick_bill = goals.get(pick, float("inf"))

    rng = random.Random(0)
    pool = sorted(goals)
    sample = rng.sample(pool, min(12, len(pool)))
    rand_best = min(sample, key=lambda i: goals[i])
    rand_bill = goals[rand_best]

    best_row = min(goals, key=lambda i: (goals[i], i))
    best_bill = goals[best_row]

    ys = list(goals.values())
    m = sum(ys) / len(ys)
    sd = (sum((y - m) ** 2 for y in ys) / len(ys)) ** 0.5
    tol = 0.01 * sd

    vals = {"picker": pick_bill, "random": rand_bill, "best": best_bill}
    ranks = dense_ranks(vals, tol)

    print("Picker looked at %d rows and chose row %d (bill %.4f)"
          % (len(res.get("labelled", [])), pick, pick_bill))
    print("Best of 12 random rows: row %d (bill %.4f)" % (rand_best, rand_bill))
    print("Cheapest config ever seen: row %d (bill %.4f)" % (best_row, best_bill))
    print("Ranks (0 is best): %s" % json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
