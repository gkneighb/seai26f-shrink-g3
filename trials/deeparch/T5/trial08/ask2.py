import sys, json
from ezr import Tbl, csv


def predict(tbl, train, row, k=5):
  ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)))[:k]
  out = []
  for y in tbl.cols.y:
    num = den = 0.0
    for d, j in ds:
      w = 1.0 / (d + 1e-6)
      num += w * train[j][y.at]
      den += w
    out.append(num / den if den else y.mid())
  return out


def main(file, extra):
  tbl = Tbl(csv(file))
  ys = tbl.cols.y
  targets = []
  for n, r in enumerate(tbl.rows):
    if n in extra or all(r[y.at] == "?" for y in ys):
      targets.append(n)
  tset = set(targets)
  train = [r for n, r in enumerate(tbl.rows)
           if n not in tset and all(r[y.at] != "?" for y in ys)]
  guesses = {}
  for n in targets:
    if train:
      g = predict(tbl, train, tbl.rows[n])
    else:
      g = [0 for _ in ys]
    guesses[str(n)] = {y.name: float(g[i]) for i, y in enumerate(ys)}
    print("row", n, guesses[str(n)])
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  ex = set()
  for a in sys.argv[2:]:
    try: ex.add(int(a))
    except ValueError: pass
  main(sys.argv[1], ex)
