import json
import random
import sys

from ask1 import load, score_rows
from ask7 import select

TOL = 0.05


def assign_ranks(vals):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = 0
    start = None
    for k in order:
        if start is None:
            start = vals[k]
        elif vals[k] - start > TOL:
            r += 1
            start = vals[k]
        ranks[k] = r
    return ranks


def analyse(path):
    header, data = load(path)
    n = len(data)
    scored, _ = score_rows(header, data, list(range(n)))
    if not scored:
        print("No fully costed plans.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    sc = {i: s for s, i in scored}
    best_row = scored[0][1]
    best = scored[0][0]

    res = select(path, budget=10)
    labelled = res[2]
    lab_sc = [(sc[i], i) for i in labelled if i in sc]
    if lab_sc:
        lab_sc.sort()
        pick = lab_sc[0][1]
    else:
        pick = res[3][0] if res[3] else 0
    pick_score = sc.get(pick, 1.0)

    rng = random.Random(1)
    bests = []
    for _ in range(500):
        s = rng.sample(range(n), min(12, n))
        v = [sc[i] for i in s if i in sc]
        bests.append(min(v) if v else 1.0)
    bests.sort()
    rand_score = bests[len(bests) // 2]

    vals = {"picker": pick_score, "random": rand_score, "best": best}
    ranks = assign_ranks(vals)

    print(f"Picker looked at goals of {len(labelled)} rows and chose row {pick} (score {pick_score:.4f}).")
    print(f"Random 12 rows: typical (median over 500 draws) best score {rand_score:.4f}; "
          f"5th-95th percentile {bests[len(bests)//20]:.4f}-{bests[-len(bests)//20-1]:.4f}.")
    print(f"True best row {best_row}: score {best:.4f}.")
    print(f"Scores within {TOL} are treated as indistinguishable (lower is better).")
    print(f"Ranks (0 best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
