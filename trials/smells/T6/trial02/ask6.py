import sys, json
from ezr import Tbl, csv
from ask1 import score


def raw_rows(file):
  out = []
  with open(file, encoding="utf-8-sig") as f:
    for line in f:
      l = line.split("%")[0].strip()
      if l != "":
        out.append([s.strip() for s in l.split(",")])
  return out[1:]


def quote(raw, val):
  if not isinstance(val, bool) and isinstance(val, (int, float)) and str(val) == raw:
    return val
  return raw


def main(file, a, b):
  tbl = Tbl(csv(file))
  raw = raw_rows(file)
  ra, rb = tbl.rows[a], tbl.rows[b]
  sa, sb = score(tbl, ra), score(tbl, rb)
  better = "a" if sa <= sb else "b"
  ys = tbl.cols.y
  reasons = []
  # goals first: the smells themselves
  for y in ys:
    if raw[a][y.at] != raw[b][y.at]:
      reasons.append((0, 0, y))
  xs = []
  for c in tbl.cols.x:
    if raw[a][c.at] != raw[b][c.at]:
      xs.append((-c.dist(ra[c.at], rb[c.at]), c.at, c))
  xs.sort(key=lambda t: (t[0], t[1]))
  chosen = [t[2] for t in reasons] + [t[2] for t in xs[:5]]
  out = []
  print("Row %d (a) vs row %d (b): row %s is the smellier method." % (
    a, b, better))
  print("Flagged more strongly because of these differences:")
  for c in chosen:
    va, vb = raw[a][c.at], raw[b][c.at]
    print("  %s: a=%s b=%s" % (c.name, va, vb))
    out.append({"column": c.name,
                "a": quote(va, ra[c.at]),
                "b": quote(vb, rb[c.at])})
  print("To act: reduce the metrics above (length, complexity, foreign "
        "data access) in the smellier method, e.g. by splitting it or "
        "moving logic to the class whose data it uses.")
  print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
