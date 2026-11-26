import sys
import json

import numpy as np

from ask1 import load, score_rows
from ask3 import compare
from ask7 import choose, BUDGET

EPS = 0.01


def evaluate(header, rows, seed=0):
    gi, vals, scores = score_rows(header, rows)
    if not scores:
        return None
    labelled, picks, _gi, _sc = choose(header, rows)
    pick = picks[0]
    examined = [n for n in labelled if n in scores]
    rng = np.random.default_rng(seed)
    ids = sorted(scores)
    rnd = [int(x) for x in rng.choice(ids, size=min(BUDGET, len(ids)), replace=False)]
    best_row = min(ids, key=lambda n: (scores[n], n))
    b = scores[best_row]
    p = scores[pick]
    rbest = min(rnd, key=lambda n: (scores[n], n))
    r = scores[rbest]

    # picker vs random: compare the whole 12-row sets, and the best of each
    ps = [scores[n] for n in examined]
    rs = [scores[n] for n in rnd]
    pv, dl, verdict = compare(ps, rs)
    picker_tied_best = p <= b + EPS
    random_tied_best = r <= b + EPS
    picker_rank = 0 if picker_tied_best else 1
    if random_tied_best:
        random_rank = 0
    elif abs(r - p) <= EPS or (verdict == "SAME" and not picker_tied_best):
        random_rank = picker_rank
    elif r < p:
        random_rank = 1 if picker_rank == 0 else 1
        picker_rank = max(picker_rank, random_rank + 1) if picker_rank > random_rank else picker_rank
    else:
        random_rank = picker_rank + 1
    return {
        "scores": scores, "pick": pick, "p": p, "examined": examined,
        "rnd": rnd, "r": r, "rbest": rbest, "best_row": best_row, "b": b,
        "verdict": verdict, "pv": pv, "dl": dl,
        "ranks": {"picker": picker_rank, "random": random_rank, "best": 0},
    }


def main():
    path = sys.argv[1]
    header, rows = load(path)
    res = evaluate(header, rows)
    if res is None:
        print("No fully costed rows to compare.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    print("Comparison by combined distance to ideal (lower is better):")
    print(f"Picker (examined {len(res['examined'])} rows): chose row {res['pick']}, "
          f"distance={res['p']:.4f}")
    print(f"Random 12 rows: best of them is row {res['rbest']}, distance={res['r']:.4f}")
    print(f"True best row in the whole set: row {res['best_row']}, distance={res['b']:.4f}")
    print(f"Picker's 12 examined vs random 12 (all rows): p={res['pv']:.4f}, "
          f"Cliff's delta={res['dl']:.3f} -> {res['verdict']}")
    rk = res["ranks"]
    print(f"Ranks (0 best, ties share): picker={rk['picker']}, random={rk['random']}, best={rk['best']}")
    print("RESULT " + json.dumps({"ranks": rk, "pick": int(res["pick"])}))


if __name__ == "__main__":
    main()
