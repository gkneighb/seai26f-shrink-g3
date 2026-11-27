import sys, json
import ezr
from ezr import Tbl, csv, srand, some, ranks, keysort


def run(path, trials=20):
  tbl = Tbl(csv(path))
  rows = tbl.rows
  idx = {id(r): i for i, r in enumerate(rows)}
  d = tbl.disty
  budget = 12

  pick_scores, rand_scores = [], []
  first_pick = None
  for k in range(trials):
    srand(ezr.the.seed + k)
    lab = tbl.acquirer(min(budget, len(rows)))
    best = lab[0]
    pick_scores.append(d(best))
    if first_pick is None:
      first_pick = idx[id(best)]
    srand(ezr.the.seed + 1000 + k)
    rs = some(rows, budget)
    rand_scores.append(min(d(r) for r in rs))

  allbest = min(rows, key=d)
  best_scores = [d(allbest)] * trials

  res = ranks({"picker": pick_scores, "random": rand_scores,
               "best": best_scores})["ranks"]

  print("rows:", len(rows), "budget:", budget, "trials:", trials)
  for name, v in (("picker", pick_scores), ("random", rand_scores),
                  ("best", best_scores)):
    s = sorted(v)
    print("%-7s median d2h %.3f  min %.3f  max %.3f  rank %d" %
          (name, s[len(s)//2], s[0], s[-1], res[name]))
  print("picked row %d, true best row %d" % (first_pick, idx[id(allbest)]))
  out = {"ranks": {"picker": res["picker"], "random": res["random"],
                   "best": res["best"]},
         "pick": first_pick}
  print("RESULT " + json.dumps(out))


if __name__ == "__main__":
  run(sys.argv[1])
