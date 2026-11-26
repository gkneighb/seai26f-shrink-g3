import sys, json
from heapq import nsmallest
from ezr import Tbl, csv

K = 7
MAXC = 25


def num(v):
  if v == "?" or isinstance(v, (str, bool)):
    return None
  return float(v)


def cands(c, vals, cur):
  d = sorted(set(v for v in vals if v != "?" and v != cur),
             key=lambda v: (isinstance(v, str), v if not isinstance(v, str) else 0))
  if len(d) > MAXC:
    d = [d[int(i * (len(d) - 1) / (MAXC - 1))] for i in range(MAXC)]
    d = sorted(set(d), key=lambda v: (isinstance(v, str), v if not isinstance(v, str) else 0))
  return d


def badness(S, labels):
  near = nsmallest(K, range(len(S)), key=lambda r: S[r])
  return sum(labels[r] for r in near)


def main(file, target):
  tbl = Tbl(csv(file))
  ys = tbl.cols.y
  row = tbl.rows[target]
  train = [r for i, r in enumerate(tbl.rows)
           if i != target and all(num(r[y.at]) is not None for y in ys)]
  names = [y.name for y in ys]
  cur = [num(row[y.at]) for y in ys]
  print("Row %d currently: %s" % (target, dict(zip(names, cur))))
  if not train:
    print("No labelled rows to learn from.")
    print("RESULT " + json.dumps({"changes": {}}))
    return
  labels = [sum(num(r[y.at]) for y in ys) for r in train]
  xs = tbl.cols.x
  vec = list(row)
  # per-column squared distances from current vector to training rows
  D = {c.at: [c.dist(vec[c.at], r[c.at]) ** 2 for r in train] for c in xs}
  S = [0.0] * len(train)
  for c in xs:
    dc = D[c.at]
    for r in range(len(train)):
      S[r] += dc[r]
  changes = {}
  base = badness(S, labels)
  for _ in range(6):
    if base == 0 and changes:
      break
    best = None
    for c in xs:
      if c.at in changes:
        continue
      old = vec[c.at]
      for v in cands(c, [r[c.at] for r in train], old):
        nd = [c.dist(v, r[c.at]) ** 2 for r in train]
        S2 = [S[r] - D[c.at][r] + nd[r] for r in range(len(train))]
        b = badness(S2, labels)
        cost = c.dist(old, v)
        key = (b, cost, c.at)
        if best is None or key < best[0]:
          best = (key, c, v, nd, S2)
    if best is None:
      break
    (b, cost, _), c, v, nd, S2 = best
    if b >= base and base != 0:
      break
    changes[c.at] = v
    vec[c.at] = v
    D[c.at] = nd
    S = S2
    base = b
    if base == 0:
      break
  out = {tbl.cols.names[a]: v for a, v in changes.items()}
  if out:
    print("Smallest change that un-flags it (nearest-neighbour model, "
          "no smelly neighbours afterwards: %s):" % ("yes" if base == 0 else "no"))
    for k, v in out.items():
      print("  %s: %s -> %s" % (k, row[tbl.cols.names.index(k)], v))
  else:
    print("No single input change found that un-flags this method.")
  print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
