import sys
import json
from ezr import Tbl, csv, srand, some, ranks, show
from ask7 import choose


def main(argv):
    path = argv[1]
    only = set(int(a) for a in argv[2:]) if len(argv) > 2 else None
    tbl = Tbl(csv(path))
    d2h = {}
    for i, r in enumerate(tbl.rows):
        if only is not None and i not in only:
            continue
        if any(r[y.at] == "?" for y in tbl.cols.y):
            continue
        d2h[i] = tbl.disty(r)
    ids = sorted(d2h)
    best_i = min(ids, key=lambda i: (d2h[i], i))
    reps = 20
    pick_scores, rand_scores = [], []
    pick = None
    for k in range(reps):
        srand(1234567891 + k)
        picks, looked = choose(path, only, 12)
        b = min(picks, key=lambda i: (d2h[i], i))
        pick_scores.append(d2h[b])
        if k == 0:
            pick = b
        srand(7654321 + k)
        rs = some(ids, 12)
        rand_scores.append(min(d2h[i] for i in rs))
    best_scores = [d2h[best_i]] * reps
    res = ranks({"picker": pick_scores, "random": rand_scores,
                 "best": best_scores})["ranks"]
    mean = lambda t: sum(t) / len(t)
    print("Distance to heaven (0 = ideal); lower is better. %d repeats each." % reps)
    print("picker (<=12 rows labelled): mean best d2h=%s  rank %d"
          % (show(mean(pick_scores)), res["picker"]))
    print("random 12 rows:              mean best d2h=%s  rank %d"
          % (show(mean(rand_scores)), res["random"]))
    print("true best row (%d):           d2h=%s  rank %d"
          % (best_i, show(d2h[best_i]), res["best"]))
    print("Picker's chosen row: %d (d2h=%s)" % (pick, show(d2h[pick])))
    print("RESULT " + json.dumps({"ranks": {"picker": res["picker"],
                                            "random": res["random"],
                                            "best": res["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv)
