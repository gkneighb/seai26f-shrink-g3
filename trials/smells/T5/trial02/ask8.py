import sys, json
from ezr import Tbl, Tree, Num, csv


def collect(t, path, out):
  if t.at is None:
    out.append((t.mu, list(path)))
    return
  collect(t.yes, path + [(t.at, True, t.v)], out)
  collect(t.no, path + [(t.at, False, t.v)], out)


def plan(tbl, row, path, vals, sds):
  bounds = {}
  for at, yes, v in path:
    lo, hi = bounds.get(at, (-float("inf"), float("inf")))
    if yes: hi = min(hi, v)
    else: lo = max(lo, v)
    bounds[at] = (lo, hi)
  changes, cost = {}, 0.0
  for at, (lo, hi) in bounds.items():
    c = tbl.cols.all[at]
    x = row[at]
    if not isinstance(c, Num):
      continue
    if x == "?" or (lo < x <= hi):
      continue
    if x <= lo:
      cand = [u for u in vals[at] if u > lo]
      if not cand or cand[0] > hi:
        return None
      new = cand[0]
    else:
      new = hi
    changes[c.name] = new
    cost += abs(new - x) / (sds[at] + 1e-9)
  return changes, cost


def main():
  rows = list(csv(sys.argv[1]))
  tbl = Tbl(rows)
  idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
  row = tbl.rows[idx]
  names = tbl.cols.names
  g1, g2 = names.index("Is_LM+"), names.index("Is_FE+")
  flag = lambda r: 1.0 if (r[g1] == 1 or r[g2] == 1) else 0.0
  print("Row %d: Is_LM+=%s Is_FE+=%s" % (idx, row[g1], row[g2]))
  if not flag(row):
    print("Method is not flagged; no change needed.")
    print("RESULT " + json.dumps({"changes": {}}))
    return
  vals = {}
  sds = {}
  for c in tbl.cols.x:
    vals[c.at] = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"})
    sds[c.at] = c.div() if isinstance(c, Num) else 1
  tree = Tree(tbl, tbl.rows, Y=flag)
  leaves = []
  collect(tree, [], leaves)
  best = None
  for mu, path in leaves:
    p = plan(tbl, row, path, vals, sds)
    if p is None: continue
    ch, cost = p
    key = (round(mu, 6), len(ch), cost)
    if best is None or key < best[0]:
      best = (key, ch, mu)
  if best is None:
    print("No tree-based change found.")
    print("RESULT " + json.dumps({"changes": {}}))
    return
  _, ch, mu = best
  print("Smallest change found (leaf flagged rate %.2f):" % mu)
  for k, v in ch.items():
    print("  %s: %s -> %s" % (k, row[names.index(k)], v))
  print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
  main()
