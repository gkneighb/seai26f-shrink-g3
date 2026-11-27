import sys
from ezr import Tbl, thing


def load(path):
  raw = []
  with open(path, encoding="utf-8-sig") as f:
    for line in f:
      l = line.split("%")[0].strip()
      if l != "":
        raw.append([s.strip() for s in l.split(",")])
  return raw


def main(path, a, b):
  raw = load(path)
  header, body = raw[0], raw[1:]
  tbl = Tbl([header] + [[thing(s) for s in r] for r in body])
  ra, rb = tbl.rows[a], tbl.rows[b]
  da, db = tbl.disty(ra), tbl.disty(rb)
  better = "a" if da <= db else "b"
  goal = tbl.cols.y[0]
  print("Row a (%d): %s = %s, distance to heaven %.3f" % (a, goal.name, body[a][goal.at], da))
  print("Row b (%d): %s = %s, distance to heaven %.3f" % (b, goal.name, body[b][goal.at], db))
  print("Launch row %s: it has the lower training bill." % better)
  diffs = []
  for c in tbl.cols.x:
    va, vb = ra[c.at], rb[c.at]
    if va == vb or va == "?" or vb == "?":
      continue
    diffs.append((c.dist(va, vb), c))
  diffs.sort(key=lambda t: -t[0])
  reasons = []
  for d, c in diffs[:3]:
    print("  %s: a=%s b=%s (normalised gap %.2f)" % (c.name, body[a][c.at], body[b][c.at], d))
    reasons.append({"column": c.name, "a": body[a][c.at], "b": body[b][c.at]})
  reasons.append({"column": goal.name, "a": body[a][goal.at], "b": body[b][goal.at]})
  import json
  print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
