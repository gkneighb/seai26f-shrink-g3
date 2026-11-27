import sys, json
from ezr import Tbl, csv


def guess(tbl, targets, k=5):
  ys = tbl.cols.y
  tset = set(targets)
  train = [r for i, r in enumerate(tbl.rows)
           if i not in tset and all(r[y.at] != "?" for y in ys)]
  out = {}
  for i in targets:
    row = tbl.rows[i]
    if not train:
      out[str(i)] = {y.name: 0 for y in ys}
      continue
    near = sorted(train, key=lambda r: tbl.distx(row, r))[:k]
    g = {}
    for y in ys:
      vals = [float(r[y.at]) for r in near]
      m = sum(vals) / len(vals)
      g[y.name] = 1 if m >= 0.5 else 0
    out[str(i)] = g
  return out


def main(file, picks=None):
  tbl = Tbl(csv(file))
  ys = tbl.cols.y
  if picks:
    targets = [i for i in picks if 0 <= i < len(tbl.rows)]
  else:
    targets = [i for i, r in enumerate(tbl.rows)
               if any(r[y.at] == "?" for y in ys)]
  guesses = guess(tbl, targets)
  print("Guesses (row numbers from 0): 1 = has the smell")
  for i in targets:
    g = guesses[str(i)]
    lm = g.get("Is_LM+")
    fe = g.get("Is_FE+")
    if lm and fe: said = "both long method and feature envy"
    elif lm: said = "long method"
    elif fe: said = "feature envy"
    else: said = "neither"
    print("row %d: %s  %s" % (i, said, g))
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], picks)
