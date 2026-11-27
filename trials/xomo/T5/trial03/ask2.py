import sys, json
from ezr import csv, Tbl


def load(file):
  return list(csv(file))


def guess(tbl, labeled, row, ys, k=5):
  # k nearest labeled rows by x-distance, inverse-distance weighted mean of goals
  near = sorted(((tbl.distx(row, r), j) for j, r in enumerate(labeled)))[:k]
  out = {}
  for y in ys:
    num = den = 0.0
    for d, j in near:
      v = labeled[j][y.at]
      if v == "?":
        continue
      w = 1.0 / (d + 1e-6)
      num += w * v
      den += w
    out[y.name] = (num / den) if den else 0.0
  return out


def main(file, picks):
  data = load(file)
  tbl = Tbl(data)
  ys = tbl.cols.y
  rows = tbl.rows
  isq = lambda r: all(r[y.at] == "?" for y in ys)
  if picks:
    targets = [i for i in picks if 0 <= i < len(rows)]
  else:
    targets = [i for i, r in enumerate(rows) if isq(r)]
  tset = set(targets)
  labeled = [r for i, r in enumerate(rows)
             if i not in tset and not any(r[y.at] == "?" for y in ys)]
  guesses = {}
  for i in targets:
    g = guess(tbl, labeled, rows[i], ys) if labeled else {y.name: 0.0 for y in ys}
    guesses[str(i)] = g
    print("row %d: %s" % (i, ", ".join("%s=%.3f" % (k, v) for k, v in g.items())))
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  if len(sys.argv) < 2:
    print("usage: python3 script.py file.csv [row numbers]")
    sys.exit(1)
  main(sys.argv[1], [int(a) for a in sys.argv[2:]])
