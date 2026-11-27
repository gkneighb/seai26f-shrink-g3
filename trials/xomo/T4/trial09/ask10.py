import sys
import io
import json
import contextlib
import numpy as np
from ask1 import load
import ask7


def picker(path):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ask7.run(path)
    res = None
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    return res["labelled"] if res else []


def run(path):
    header, rows = load(path)
    n = len(rows)
    goals = [(i, -1 if h.endswith("-") else 1) for i, h in enumerate(header)
             if h.endswith("-") or h.endswith("+")]
    if n == 0:
        print("No plans.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": -1}))
        return
    truth = ask7.score_rows(header, rows, goals, list(range(n)))
    labelled = picker(path)
    lab_scores = ask7.score_rows(header, rows, goals, labelled)
    pick = labelled[int(np.argmin(lab_scores))]
    s_pick = float(truth[pick])
    s_best = float(truth.min())
    best_row = int(np.argmin(truth))

    rng = np.random.RandomState(1)
    k = min(12, n)
    draws = np.array([truth[rng.choice(n, k, replace=False)].min()
                      for _ in range(500)])
    lo, hi = np.percentile(draws, [5, 95])
    s_rand = float(np.median(draws))

    def tied_random(v):
        return lo - 1e-9 <= v <= hi + 1e-9

    items = sorted([("picker", s_pick), ("random", s_rand), ("best", s_best)],
                   key=lambda t: t[1])
    ranks = {}
    rank = -1
    anchor = None
    for name, v in items:
        if anchor is not None:
            an, av = anchor
            if name == "random" or an == "random":
                other = av if name == "random" else v
                same = tied_random(other)
            else:
                same = abs(v - av) <= 1e-9
            if same:
                ranks[name] = ranks[an]
                continue
        rank += 1
        ranks[name] = rank
        anchor = (name, v)

    print(f"Picker looked at the goals of {len(labelled)} plans and chose row {pick} "
          f"(score {s_pick:.3f}, 0 is ideal).")
    print(f"Random: best of {k} random plans, median over 500 draws = {s_rand:.3f} "
          f"(90% range {lo:.3f} to {hi:.3f}).")
    print(f"True best plan in the whole set: row {best_row}, score {s_best:.3f}.")
    print("Ranks (0 best, ties shared): "
          + ", ".join(f"{a}={b}" for a, b in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    run(sys.argv[1])
