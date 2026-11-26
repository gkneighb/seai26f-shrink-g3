import sys
import json
import random

from ask1 import load, rank
from ask7 import select, BUDGET

TOL = 0.01


def evaluate(header, rows):
    _, scored = rank(header, rows)
    score = {n: d for d, n, _ in scored}
    if not score:
        return None
    labelled, picks, _ = select(header, rows)
    cand = [n for n in picks if n in score]
    pick = cand[0] if cand else None
    rng = random.Random(1)
    pool = sorted(score)
    draw = rng.sample(pool, min(BUDGET, len(pool)))
    rpick = min(draw, key=lambda n: (score[n], n))
    best = scored[0][1]
    # average random outcome over many draws, for context
    tot = 0.0
    reps = 200
    for _ in range(reps):
        s = rng.sample(pool, min(BUDGET, len(pool)))
        tot += min(score[n] for n in s)
    return score, labelled, pick, draw, rpick, best, tot / reps


def dense_ranks(vals):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = 0
    prev = None
    for k in order:
        if prev is not None and vals[k] - prev > TOL:
            r += 1
        if prev is None:
            prev = vals[k]
        ranks[k] = r
        prev = vals[k] if vals[k] - prev > TOL else prev
    return ranks


def main():
    path = sys.argv[1]
    header, rows = load(path)
    res = evaluate(header, rows)
    if res is None:
        print("No fully costed plans.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    score, labelled, pick, draw, rpick, best, avg = res
    vals = {"picker": score[pick], "random": score[rpick], "best": score[best]}
    ranks = dense_ranks(vals)
    print("Score = distance to ideal over normalised EFFORT, MONTHS, DEFECTS, RISKS (lower is better).")
    print(f"Picker (saw goals of {len(labelled)} rows): chose row {pick}, score={score[pick]:.4f}")
    print(f"Random 12 ({', '.join(map(str, draw))}): best is row {rpick}, score={score[rpick]:.4f}")
    print(f"  (average best-of-12 over 200 random draws: {avg:.4f})")
    print(f"Best in whole set: row {best}, score={score[best]:.4f}")
    print(f"Scores within {TOL} are treated as indistinguishable and share a rank.")
    print(f"Ranks (0 is best): picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
