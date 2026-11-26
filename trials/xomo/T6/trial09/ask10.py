import sys, json
from ezr import Tbl, csv, srand, the, shuffle, adds
from ask7 import choose, load, scores


def rank_of(vals, tol):
    order = sorted(vals, key=lambda k: vals[k])
    out, rank, anchor = {}, -1, None
    for k in order:
        if anchor is None or vals[k] - vals[anchor] > tol:
            rank += 1
            anchor = k
        out[k] = rank
    return out


def main(path, args):
    lab, picks, sc, header, ys, hidden = choose(path)
    n = len(hidden)
    allsc = scores(header, ys, hidden, list(range(n)))
    pick = picks[0]
    pick_score = allsc[pick]
    best = min(range(n), key=lambda i: (allsc[i], i))
    best_score = allsc[best]

    srand(the.seed)
    trials = []
    first = None
    for _ in range(30):
        idx = shuffle(list(range(n)))[:min(12, n)]
        b = min(idx, key=lambda i: allsc[i])
        if first is None:
            first = idx
        trials.append(allsc[b])
    trials.sort()
    rand_score = trials[len(trials) // 2]

    finite = [v for v in allsc.values() if v != float("inf")]
    sd = adds(finite).div()
    tol = 0.35 * sd
    vals = {"picker": pick_score, "random": rand_score, "best": best_score}
    ranks = rank_of(vals, tol)

    print("Distance to heaven over all %d plans (lower is better):" % n)
    print("  picker (12 labelled, chose row %d): %.4f" % (pick, pick_score))
    print("  random 12 (best of 12, median of 30 draws): %.4f" % rand_score)
    print("  true best plan (row %d): %.4f" % (best, best_score))
    print("Plans within %.4f of each other are treated as indistinguishable." % tol)
    print("Ranks (0 = best): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
