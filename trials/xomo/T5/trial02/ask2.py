import sys, json
from ezr import Tbl, csv, rounded


def guess(tbl, row, train, k=5):
  near = sorted(train, key=lambda r: tbl.distx(row, r))[:k]
  out = {}
  for y in tbl.cols.y:
    vals = [r[y.at] for r in near if r[y.at] != "?"]
    out[y.name] = (sum(vals) / len(vals)) if vals else y.mid()
  return out


def main(file, picks=None):
  tbl = Tbl(csv(file))
  ys = tbl.cols.y
  unknown = lambda r: all(r[y.at] == "?" for y in ys)
  if picks:
    targets = [p for p in picks if 0 <= p < len(tbl.rows)]
  else:
    targets = [i for i, r in enumerate(tbl.rows) if unknown(r)]
  tset = set(targets)
  train = [r for i, r in enumerate(tbl.rows)
           if i not in tset and all(r[y.at] != "?" for y in ys)]
  guesses = {}
  for i in targets:
    g = guess(tbl, tbl.rows[i], train) if train else {y.name: y.mid() for y in ys}
    guesses[str(i)] = {k: rounded(v, 3) for k, v in g.items()}
    print("row", i, guesses[str(i)])
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  args = sys.argv[1:]
  picks = [int(a) for a in args[1:]] if len(args) > 1 else None
  main(args[0], picks)
