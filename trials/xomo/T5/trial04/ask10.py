import sys, json
from ezr import Tbl, csv, shuffle, srand, ranks, show

N = 20      # repeated trials
BUDGET = 12


def load(path):
  t = Tbl(csv(path))
  return t, {id(r): i for i, r in enumerate(t.rows)}


def main(path):
  srand(1234567891)
  t, idx = load(path)
  Y = t.Y()
  ys = {id(r): Y(r) for r in t.rows}
  best_row = min(t.rows, key=lambda r: ys[id(r)])
  best = ys[id(best_row)]

  picker, rnd = [], []
  first = None
  for k in range(N):
    lab = t.acquirer(BUDGET)
    assert len(lab) <= BUDGET
    p = lab[0]
    if first is None:
      first = p
    picker.append(ys[id(p)])
    rs = shuffle(t.rows)[:BUDGET]
    rnd.append(min(ys[id(r)] for r in rs))

  res = ranks({"picker": picker, "random": rnd, "best": [best] * N})
  rk = res["ranks"]

  def med(v):
    return sorted(v)[len(v) // 2]

  print("rows: %d, labels per picker: at most %d, trials: %d" % (len(t.rows), BUDGET, N))
  print("distance to heaven (0 = best), median over trials:")
  print("  picker: %s" % show(med(picker)))
  print("  random: %s" % show(med(rnd)))
  print("  best  : %s" % show(best))
  print("ranks (0 = best, ties share): %s" % show(rk))
  print("picked row %d (true best row %d)" % (idx[id(first)], idx[id(best_row)]))
  out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                   "best": rk["best"]},
         "pick": idx[id(first)]}
  print("RESULT " + json.dumps(out))


if __name__ == "__main__":
  main(sys.argv[1])
