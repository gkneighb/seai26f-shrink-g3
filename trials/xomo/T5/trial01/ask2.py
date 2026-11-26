import sys, json
from ezr import Tbl, csv, rounded


def is_missing(v):
  return v == "?"


def predict(tbl, target, train, k=5):
  ds = sorted(((tbl.distx(target, r), r) for r in train), key=lambda p: p[0])[:k]
  out = {}
  for y in tbl.cols.y:
    num = den = 0.0
    for d, r in ds:
      w = 1.0 / (d + 1e-3)
      num += w * r[y.at]
      den += w
    out[y.name] = num / den if den else y.mid()
  return out


def main(file, picks=None):
  tbl = Tbl(csv(file))
  ys = tbl.cols.y
  rows = tbl.rows
  if picks:
    targets = [i for i in picks if 0 <= i < len(rows)]
  else:
    targets = [i for i, r in enumerate(rows)
               if all(is_missing(r[y.at]) for y in ys)]
  tset = set(targets)
  train = [r for i, r in enumerate(rows)
           if i not in tset and not any(is_missing(r[y.at]) for y in ys)]
  guesses = {}
  for i in targets:
    if not train:
      g = {y.name: y.mid() for y in ys}
    else:
      g = predict(tbl, rows[i], train)
    guesses[str(i)] = {k: float(rounded(v, 3)) for k, v in g.items()}
    print("row", i, "guess:", guesses[str(i)])
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
  main(sys.argv[1], picks)
