import sys
import json
import random
from ask1 import load, goal_indices, to_num, score_rows
from ask4 import goal_values, history_scores
from ask7 import choose

EPS = 1e-9
SAMPLE = 12


def evaluate(header, data):
    n = len(data)
    gi, vals, scores = score_rows(header, data, list(range(n)))
    labelled, picks, pred = choose(header, data)
    seen = [r for r in labelled if r in scores]
    if not seen:
        return None
    hist = {r: goal_values(header, data, gi, r) for r in seen}
    hs = history_scores(header, gi, hist)
    pick = min(seen, key=lambda r: (hs[r], r))
    rng = random.Random(0)
    pool = sorted(scores)
    rand = rng.sample(pool, min(SAMPLE, len(pool)))
    rbest = min(rand, key=lambda r: (scores[r], r))
    best = min(pool, key=lambda r: (scores[r], r))
    return scores, labelled, pick, rand, rbest, best


def dense_ranks(vals):
    uniq = []
    for v in sorted(vals.values()):
        if not uniq or v - uniq[-1] > EPS:
            uniq.append(v)
    out = {}
    for k, v in vals.items():
        out[k] = sum(1 for u in uniq if u < v - EPS)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    res = evaluate(header, data)
    if res is None:
        print("No rows with complete goals.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    scores, labelled, pick, rand, rbest, best = res
    sc = {"picker": scores[pick], "random": scores[rbest], "best": scores[best]}
    ranks = dense_ranks(sc)
    print("Distance from ideal (lower is better; normalised over all rows)")
    print("Picker looked at goals of %d rows: %s" % (len(labelled), " ".join(map(str, labelled))))
    print("Picker's choice: row %d, score %.4f" % (pick, sc["picker"]))
    print("Random twelve: %s" % " ".join(map(str, sorted(rand))))
    print("Best of random twelve: row %d, score %.4f" % (rbest, sc["random"]))
    print("True best row in set: row %d, score %.4f" % (best, sc["best"]))
    for k in ("picker", "random", "best"):
        print("rank %s = %d" % (k, ranks[k]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
