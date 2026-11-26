import sys
from ezr import *
import ezr


def main(file, argv=()):
  t = Tbl(csv(file))
  idx = {id(r): i for i, r in enumerate(t.rows)}
  ezr.the.budget = 12
  Y = t.Y()
  trials = 20

  picks, pickrows = [], []
  for k in range(trials):
    srand(ezr.the.seed + k)
    lab = t.acquirer(12)
    b = lab[0]
    pickrows.append(b)
    picks.append(Y(b))

  rnd = []
  for k in range(trials):
    srand(ezr.the.seed + 1000 + k)
    s = some(t.rows, 12)
    rnd.append(min(Y(r) for r in s))

  best_row = min(t.rows, key=Y)
  best = [Y(best_row)] * trials

  r = ranks({"picker": picks, "random": rnd, "best": best})["ranks"]
  pick = idx[id(pickrows[0])]

  print("rows:", len(t.rows))
  print("true best row", idx[id(best_row)], "bill", best_row[t.cols.y[0].at],
        "d2h", rounded(best[0], 3))
  print("picker (12 labels) first pick row", pick,
        "bill", pickrows[0][t.cols.y[0].at])
  print("median d2h  picker %s  random %s  best %s" % (
    rounded(sorted(picks)[trials // 2], 3),
    rounded(sorted(rnd)[trials // 2], 3), rounded(best[0], 3)))
  print("ranks (0 best):", r)
  import json
  print("RESULT " + json.dumps({"ranks": {"picker": r["picker"],
                                          "random": r["random"],
                                          "best": r["best"]},
                                "pick": pick}))


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2:])
