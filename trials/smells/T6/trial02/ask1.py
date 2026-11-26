import sys, json
from ezr import Tbl, csv


def score(tbl, row):
  ys = tbl.cols.y
  if any(row[y.at] == "?" for y in ys):
    return (9, 0, 0)
  d = tbl.disty(row)
  raw = sum(float(row[y.at]) for y in ys)
  loc = row[tbl.cols.names.index("LOC_method")] if "LOC_method" in tbl.cols.names else 0
  loc = loc if isinstance(loc, (int, float)) else 0
  return (d, -raw, -loc)


def main(file, picks=None):
  tbl = Tbl(csv(file))
  idx = list(range(len(tbl.rows)))
  if picks:
    idx = [i for i in picks if 0 <= i < len(tbl.rows)]
  ranked = sorted(idx, key=lambda i: score(tbl, tbl.rows[i]))
  best = ranked[:5]
  names = [y.name for y in tbl.cols.y]
  print("Smelliest methods (row numbers from 0), best first:")
  print("row\t" + "\t".join(names) + "\td2h")
  for i in best:
    r = tbl.rows[i]
    print("%d\t%s\t%.3f" % (i, "\t".join(str(r[y.at]) for y in tbl.cols.y),
                            score(tbl, r)[0]))
  print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], picks)
