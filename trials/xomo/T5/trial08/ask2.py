import sys, json
from ezr import Tbl, Num, csv


def load(file):
  src = list(csv(file))
  head = src[0]
  num = [h[:1].isupper() for h in head]
  rows = [head]
  for r in src[1:]:
    r = list(r)
    for j, v in enumerate(r):
      if j < len(num) and num[j] and isinstance(v, str) and v != "?":
        r[j] = "?"
    rows.append(r)
  return Tbl(rows)


def guess(tbl, row, train, k=5):
  ys = tbl.cols.y
  ds = sorted(((tbl.distx(row, r), n) for n, r in enumerate(train)),
              key=lambda p: p[0])[:k]
  out = {}
  for y in ys:
    num = den = 0
    for d, n in ds:
      w = 1 / (d + 0.05)
      num += w * train[n][y.at]
      den += w
    out[y.name] = num / den if den else 0
  return out


def main(file, picks):
  tbl = load(file)
  ys = tbl.cols.y
  unl = lambda r: all(r[y.at] == "?" for y in ys)
  lab = lambda r: all(r[y.at] != "?" and not isinstance(r[y.at], str) for y in ys)
  targets = picks if picks else [i for i, r in enumerate(tbl.rows) if unl(r)]
  train = [r for r in tbl.rows if lab(r)]
  guesses = {}
  for i in targets:
    if i < 0 or i >= len(tbl.rows): continue
    row = tbl.rows[i]
    t = [r for r in train if r is not row]
    if t:
      g = guess(tbl, row, t)
    else:
      g = {y.name: 0 for y in ys}
    guesses[str(i)] = {k: round(float(v), 4) for k, v in g.items()}
    print("row", i, guesses[str(i)])
  print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]]
  main(sys.argv[1], picks)
