import sys, json
from ezr import Tbl, csv, Num

K = 5
REF = 300


def prep(tbl):
  cols = tbl.cols.x
  out = []
  for c in cols:
    isnum = isinstance(c, Num)
    vals = []
    for r in tbl.rows:
      v = r[c.at]
      if v == "?":
        vals.append("?")
      elif isnum:
        vals.append(c.norm(float(v)) if not isinstance(v, str) else "?")
      else:
        vals.append(v)
    out.append((isnum, vals))
  return out


def gap(isnum, a, b):
  if a == "?" and b == "?":
    return 1
  if a == "?":
    return (0 if b > 0.5 else 1) if isnum else 1
  if b == "?":
    return (0 if a > 0.5 else 1) if isnum else 1
  if isnum:
    return abs(a - b)
  return 0 if a == b else 1


def dist(P, i, j):
  s = 0.0
  for isnum, vals in P:
    d = gap(isnum, vals[i], vals[j])
    s += d * d
  return (s / max(1, len(P))) ** 0.5


def scores(tbl):
  n = len(tbl.rows)
  P = prep(tbl)
  if n <= REF:
    ref = list(range(n))
  else:
    ref = sorted(set(int(i * (n - 1) / (REF - 1)) for i in range(REF)))
  out = []
  for i in range(n):
    ds = sorted(dist(P, i, j) for j in ref if j != i)[:K]
    out.append(sum(ds) / len(ds) if ds else 0.0)
  return out


def main(file):
  tbl = Tbl(csv(file))
  n = len(tbl.rows)
  sc = scores(tbl)
  order = sorted(range(n), key=lambda i: (-sc[i], i))
  strange = order[:5]
  print("Strangest methods (row numbers from 0), most unlike the rest first,")
  print("judged on the code metrics only (mean distance to nearest neighbours):")
  names = tbl.cols.names
  loc = names.index("LOC_method") if "LOC_method" in names else None
  for i in strange:
    extra = ""
    if loc is not None:
      extra = "  LOC=%s" % tbl.rows[i][loc]
    print("row %d: strangeness %.3f%s" % (i, sc[i], extra))
  print("These are candidates for generated or otherwise atypical code; "
        "check them by hand.")
  print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
  main(sys.argv[1])
