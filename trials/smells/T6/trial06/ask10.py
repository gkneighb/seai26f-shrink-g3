import sys
import json
import ezr
import ask7


def evaluate(header, rows, k=12):
    ezr.srand(ezr.the.seed)
    labelled, picks, gs = ask7.choose(header, rows, k)
    n = len(rows)
    val = lambda i: ask7.goalsum(rows[i], header)
    pick_vals = [val(i) for i in picks]
    rnd = ezr.some(list(range(n)), k)
    rnd_vals = [val(i) for i in rnd]
    best_i = max(range(n), key=lambda i: (val(i), -i))
    best_vals = [val(best_i)] * max(1, len(picks))
    # the picker's single chosen row: best among rows it labelled
    pick = max(labelled, key=lambda i: (gs[i], -i)) if labelled else picks[0]
    r = ezr.ranks({"picker": pick_vals, "random": rnd_vals,
                   "best": best_vals}, big=True)["ranks"]
    return r, pick, pick_vals, rnd_vals, val(best_i), best_i


def main(path, picks=None):
    data = list(ezr.csv(path))
    header, rows = data[0], data[1:]
    r, pick, pv, rv, bv, bi = evaluate(header, rows)
    print("Picker's twelve: goal sum mean %.3f, max %g" % (sum(pv) / len(pv), max(pv)))
    print("Random twelve:   goal sum mean %.3f, max %g" % (sum(rv) / len(rv), max(rv)))
    print("Worst offender in codebase: row %d, goal sum %g" % (bi, bv))
    print("Ranks (0 = best): %s" % json.dumps(r))
    print("RESULT " + json.dumps({"ranks": {"picker": r["picker"],
                                            "random": r["random"],
                                            "best": r["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
