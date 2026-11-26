import sys, json
from ezr import csv, Tbl, Num

K = 5


def load(file):
  rows = list(csv(file))
  return rows[0], rows[1:]


def clean(header, data):
  # a Num column holding text cannot be summarised: blank those cells
  for at, name in enumerate(header):
    if name[:1].isupper() and not name.endswith(("+", "-")):
      for r in data:
        v = r[at]
        if v != "?" and (isinstance(v, bool) or not isinstance(v, (int, float))):
          r[at] = "?"


def guess(file, picks=None):
  header, data = load(file)
  clean(header, data)
  tbl0 = Tbl([header])
  ys = [c for c in tbl0.cols.y]
  yat = [c.at for c in ys]
  unknown = lambda r: all(r[a] == "?" for a in yat)
  if picks:
    targets = [i for i in picks if 0 <= i < len(data)]
  else:
    targets = [i for i, r in enumerate(data) if unknown(r)]
  tset = set(targets)
  train = [r for i, r in enumerate(data)
           if i not in tset and not any(r[a] == "?" for a in yat)]
  tbl = Tbl([header] + train)
  out = {}
  for i in targets:
    row = data[i]
    if train:
      ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)))[:K]
      ws = [1.0 / (d + 1e-3) for d, _ in ds]
      g = {}
      for c in ys:
        g[c.name] = sum(w * train[j][c.at] for w, (_, j) in zip(ws, ds)) / sum(ws)
    else:
      g = {c.name: 0 for c in ys}
    out[str(i)] = g
  return out


def main(argv):
  picks = [int(a) for a in argv[2:]] if len(argv) > 2 else None
  res = guess(argv[1], picks)
  for k, g in res.items():
    print("row", k, " ".join("%s=%.2f" % (n, v) for n, v in g.items()))
  print("RESULT " + json.dumps({"guesses": res}))


if __name__ == "__main__":
  main(sys.argv)
