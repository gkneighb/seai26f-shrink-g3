import sys, json
from itertools import combinations
from ezr import Tbl, Tree, csv


def load(file):
  return Tbl(csv(file))


def scale(tbl, c):
  s = c.div()
  return s if s > 0 else 1.0


def main(file, rown):
  tbl = load(file)
  rows = tbl.rows
  yat = tbl.cols.y[0].at
  xs = tbl.cols.x
  costs = sorted(r[yat] for r in rows)
  med = costs[len(costs) // 2]
  row = rows[rown]
  print("row %d cost %s, median cost %s" % (rown, row[yat], med))
  if row[yat] < med:
    print("Already under the median; no change needed.")
    print("RESULT " + json.dumps({"changes": {}}))
    return

  sc = {c.at: scale(tbl, c) for c in xs}

  def size(changes):
    return sum(abs(v - row[a]) / sc[a] if not isinstance(v, str)
               else 1.0 for a, v in changes.items())

  best = None  # (k, size, source, changes{at: v})
  # 1) measured rows cheaper than median
  for r in rows:
    if r is row or r[yat] >= med: continue
    ch = {c.at: r[c.at] for c in xs if r[c.at] != row[c.at]}
    if not ch: continue
    cand = (len(ch), size(ch), 0, ch)
    if best is None or cand[:3] < best[:3]: best = cand

  # 2) tree surrogate, 1 or 2 knob changes
  tree = Tree(tbl, rows)
  thr = tbl.disty(sorted(rows, key=lambda r: r[yat])[len(rows) // 2])
  vals = {c.at: sorted(set(r[c.at] for r in rows if r[c.at] != "?"))
          for c in xs}
  maxk = 2 if best is None else min(2, best[0])
  for k in range(1, maxk + 1):
    found = None
    for cs in combinations(xs, k):
      def rec(i, ch):
        nonlocal found
        if i == len(cs):
          t = list(row)
          for a, v in ch.items(): t[a] = v
          if tree.leaf(tbl, t) < thr:
            cand = (k, size(ch), 1, dict(ch))
            if found is None or cand[:3] < found[:3]: found = cand
          return
        a = cs[i].at
        for v in vals[a]:
          if v != row[a]:
            ch[a] = v
            rec(i + 1, ch)
            del ch[a]
      rec(0, {})
    if found and (best is None or found[:3] < best[:3]):
      best = found
    if found: break

  if best is None:
    print("No cheaper configuration found.")
    print("RESULT " + json.dumps({"changes": {}}))
    return
  names = tbl.cols.names
  out = {names[a]: v for a, v in best[3].items()}
  how = "measured cheaper run" if best[2] == 0 else "tree-model estimate"
  print("Smallest change found (%d knob(s), via %s):" % (best[0], how))
  for a, v in best[3].items():
    print("  %s: %s -> %s" % (names[a], row[a], v))
  print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
