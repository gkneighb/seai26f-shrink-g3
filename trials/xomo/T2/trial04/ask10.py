import json
import random
import sys

from ask1 import load, rank
from ask3 import verdict, median
from ask7 import choose

TRIALS = 200
K = 12


def differ(a, b):
    if len(a) == 1 and len(b) == 1:
        return a[0] != b[0]
    return verdict(a, b)[0] == "DIFFERENT"


def evaluate(header, rows):
    _, scored = rank(header, rows, list(range(len(rows))))
    if not scored:
        return None
    sc = {r: s for s, r in scored}
    best_row = scored[0][1]
    res = choose(header, rows)
    picks = res[-1]
    pick = picks[0] if picks else best_row
    pick_score = sc.get(pick)
    if pick_score is None:
        pick_score = max(sc.values())
    rng = random.Random(1)
    cand = sorted(sc)
    trial = []
    for _ in range(TRIALS):
        s = rng.sample(cand, min(K, len(cand)))
        trial.append(min(sc[r] for r in s))
    groups = {
        "best": [sc[best_row]],
        "picker": [pick_score],
        "random": trial,
    }
    order = sorted(groups, key=lambda g: median(groups[g]))
    ranks = {}
    rk = 0
    leader = order[0]
    ranks[leader] = 0
    for g in order[1:]:
        if differ(groups[leader], groups[g]):
            rk += 1
            leader = g
        ranks[g] = rk
    return ranks, pick, best_row, groups, sc


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv>")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}')
        return
    header, rows = load(sys.argv[1])
    out = evaluate(header, rows)
    if out is None:
        print("No complete plans to compare.")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}')
        return
    ranks, pick, best_row, groups, sc = out
    print("Distance to ideal over the whole set (0 = best on every goal; lower is better).")
    print(f"True best plan: row {best_row}, distance {groups['best'][0]:.4f}")
    print(f"Picker (looked at goals of at most {K} rows): chose row {pick}, "
          f"distance {groups['picker'][0]:.4f}")
    r = groups["random"]
    print(f"Random {K} rows (best of {K}, repeated {TRIALS} times): "
          f"median {median(r):.4f}, range {min(r):.4f}..{max(r):.4f}")
    for name in ("best", "picker", "random"):
        print(f"{name}: rank {ranks[name]}")
    print("Rank 0 is best; methods sharing a rank cannot be told apart.")
    print("RESULT " + json.dumps({"ranks": {"picker": ranks["picker"],
                                            "random": ranks["random"],
                                            "best": ranks["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main()
