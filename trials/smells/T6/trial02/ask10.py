import sys, json
from ezr import Tbl, csv, ranks, shuffle, some, srand
from ask7 import heuristic, BUDGET

TRIALS = 20


def d2h(tbl, i):
  r = tbl.rows[i]
  if any(r[y.at] == "?" for y in tbl.cols.y):
    return 9.0
  return tbl.disty(r)


def pick(tbl, idx):
  """Rank rows by x-only heuristic, look at goals of the top BUDGET, return best."""
  sub = tbl.clone([tbl.rows[i] for i in idx])
  tot = heuristic(sub)
  order = sorted(range(len(idx)), key=lambda k: (-tot[k], k))[:BUDGET]
  best = min(order, key=lambda k: (d2h(tbl, idx[k]), -tot[k], k))
  return idx[best]


def main(file):
  tbl = Tbl(csv(file))
  n = len(tbl.rows)
  allidx = list(range(n))
  srand(1234567891)
  chosen = pick(tbl, allidx)
  picker = [d2h(tbl, chosen)]
  for _ in range(TRIALS - 1):
    sub = sorted(some(allidx, max(BUDGET, int(0.8 * n))))
    picker.append(d2h(tbl, pick(tbl, sub)))
  rnd = []
  for _ in range(TRIALS):
    rows = some(allidx, BUDGET)
    rnd.append(min(d2h(tbl, i) for i in rows))
  bestd = min(d2h(tbl, i) for i in allidx)
  bestrow = min(allidx, key=lambda i: (d2h(tbl, i), i))
  best = [bestd] * TRIALS
  res = ranks({"picker": picker, "random": rnd, "best": best})
  rk = res["ranks"]
  mean = lambda t: sum(t) / len(t)
  print("Distance to heaven (0 = best), over %d trials each:" % TRIALS)
  print("  picker (12 labels): mean %.3f; chosen row %d (d2h %.3f)" % (mean(picker), chosen, picker[0]))
  print("  12 random rows (best of them): mean %.3f" % mean(rnd))
  print("  true best row in codebase: row %d, d2h %.3f" % (bestrow, bestd))
  print("Ranks (0 = best, ties share a rank): %s" % rk)
  out = {"ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
         "pick": chosen}
  print("RESULT " + json.dumps(out))


if __name__ == "__main__":
  main(sys.argv[1])
