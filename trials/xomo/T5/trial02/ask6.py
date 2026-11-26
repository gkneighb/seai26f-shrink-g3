import sys
from ezr import Tbl, csv, minkowski, show


def raw_rows(path):
  # Same row filtering as ezr.csv, but keeps the cell text exactly as written.
  out = []
  with open(path, encoding="utf-8-sig") as f:
    for line in f:
      l = line.split("%")[0].strip()
      if l != "":
        out.append([s.strip() for s in l.split(",")])
  return out


def goal_gap(y, v):
  if v == "?":
    return None
  return abs(y.norm(v) - y.heaven)


def overall(tbl, row):
  gaps = [goal_gap(y, row[y.at]) for y in tbl.cols.y]
  gaps = [g for g in gaps if g is not None]
  if not gaps:
    return float("inf")
  return minkowski_simple(gaps)


def minkowski_simple(gaps):
  from ezr import the
  n = len(gaps)
  return (sum(g ** the.p for g in gaps) / n) ** (1 / the.p)


def main(path, ia, ib):
  tbl = Tbl(csv(path))
  raw = raw_rows(path)[1:]
  ra, rb = tbl.rows[ia], tbl.rows[ib]
  sa, sb = raw[ia], raw[ib]
  da, db = overall(tbl, ra), overall(tbl, rb)
  better = "a" if da <= db else "b"
  win, lose = (ra, rb) if better == "a" else (rb, ra)

  print("Plan A is row %d, plan B is row %d." % (ia, ib))
  print("Distance to the ideal (all goals at their best; 0 is perfect, lower is better):")
  print("  plan A: %s   plan B: %s" % (show(da), show(db)))
  print("Plan %s is closer to the ideal, so it is the better plan." % better.upper())
  print()

  items = []
  for y in tbl.cols.y:
    ga, gb = goal_gap(y, ra[y.at]), goal_gap(y, rb[y.at])
    if ga is None or gb is None:
      continue
    if ra[y.at] == rb[y.at]:
      continue
    name = y.name
    base = name.rstrip("+-")
    va, vb = sa[y.at], sb[y.at]
    a_wins = ga < gb
    sup = (a_wins and better == "a") or ((not a_wins) and better == "b")
    items.append((0 if sup else 1, -abs(ga - gb), name, base, va, vb, a_wins, y))
  items.sort(key=lambda t: (t[0], t[1]))

  reasons = []
  for sup, _, name, base, va, vb, a_wins, y in items:
    w = "A" if a_wins else "B"
    dirn = "higher is better" if y.heaven == 1 else "lower is better"
    if sup == 0:
      print("In favour: %s is better under plan %s (A=%s, B=%s; %s)." % (base, w, va, vb, dirn))
    else:
      print("Against (trade-off): %s is better under plan %s (A=%s, B=%s; %s)." % (base, w, va, vb, dirn))
    reasons.append({"column": name, "a": va, "b": vb})

  if not reasons:
    print("The two plans have identical goal values; nothing separates them.")

  import json
  print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
  args = sys.argv[1:]
  ia = int(args[1]) if len(args) > 1 else 0
  ib = int(args[2]) if len(args) > 2 else 1
  main(args[0], ia, ib)
