import sys
import io
import json
import random
import contextlib

from ask1 import to_num
from ask2 import build
import ask7


def get_picker(path, subset):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ask7.run(path, subset)
    res = {}
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            try:
                res = json.loads(line[7:])
            except ValueError:
                pass
    return res


def dense_ranks(vals, tol=1e-9):
    order = sorted(set(vals.values()))
    uniq = []
    for v in order:
        if not uniq or abs(v - uniq[-1]) > tol * max(1.0, abs(v)):
            uniq.append(v)
    out = {}
    for k, v in vals.items():
        for r, u in enumerate(uniq):
            if abs(v - u) <= tol * max(1.0, abs(u)):
                out[k] = r
                break
    return out


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    goal = {}
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            goal[i] = v
    if not goal:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": None}))
        return

    res = get_picker(path, subset)
    labelled = [i for i in res.get("labelled", []) if i in goal]
    if labelled:
        pick = min(labelled, key=lambda i: (goal[i], i))
    else:
        pick = min(goal, key=lambda i: (goal[i], i))

    rng = random.Random(12345)
    cand = sorted(goal)
    rand_rows = rng.sample(cand, min(12, len(cand)))
    rand_best = min(rand_rows, key=lambda i: (goal[i], i))
    true_best = min(cand, key=lambda i: (goal[i], i))

    vals = {"picker": goal[pick], "random": goal[rand_best], "best": goal[true_best]}
    ranks = dense_ranks(vals)

    print("Picker (looked at %d rows' bills): chose row %d, bill %.6g"
          % (len(res.get("labelled", [])), pick, goal[pick]))
    print("Random 12 rows %s: cheapest is row %d, bill %.6g"
          % (rand_rows, rand_best, goal[rand_best]))
    print("Cheapest config in the data: row %d, bill %.6g" % (true_best, goal[true_best]))
    print("Ranks (0 = best, ties share a rank): picker %d, random %d, best %d"
          % (ranks["picker"], ranks["random"], ranks["best"]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
