import sys, json
from ezr import csv, Tbl, rounded


def load(path):
  rows = list(csv(path))
  header, data = rows[0], rows[1:]
  header = list(header)
  if header and header[0] == "DATA":
    header[0] = "dataX"          # ignored column, symbolic is safe
  return header, data


def main(path, picks=None):
  header, data = load(path)
  tbl = Tbl([header] + data)
  ys = tbl.cols.y
  cand = range(len(data)) if picks is None else picks
  scored = []
  for i in cand:
    if i < 0 or i >= len(data): continue
    r = tbl.rows[i]
    if any(r[y.at] == "?" for y in ys): continue
    scored.append((tbl.disty(r), i))
  scored.sort(key=lambda t: (t[0], t[1]))
  best = scored[:5]
  print("Best plans (lowest distance to heaven over %s):"
        % ", ".join(y.name for y in ys))
  for d, i in best:
    r = tbl.rows[i]
    print("row %d  d2h=%s  %s" % (
      i, rounded(d, 3),
      "  ".join("%s=%s" % (y.name, rounded(r[y.at])) for y in ys)))
  print("RESULT " + json.dumps({"best": [i for _, i in best]}))


if __name__ == "__main__":
  if len(sys.argv) < 2:
    sys.exit("usage: script.py data.csv [row numbers]")
  picks = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], picks)
