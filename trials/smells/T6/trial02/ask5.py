import sys, json
from bisect import bisect_left, bisect_right
from math import sqrt
from ezr import Tbl, csv, Num


def num(v):
  if v == "?" or isinstance(v, str):
    return None
  return float(v)


def smelly(tbl, row):
  vals = []
  for y in tbl.cols.y:
    v = num(row[y.at])
    if v is None:
      return None
    vals.append(v)
  if not vals:
    return None
  return 1 if any(v >= 0.5 for v in vals) else 0


def best_interval(pairs, base):
  pairs.sort(key=lambda p: p[0])
  xs = [p[0] for p in pairs]
  pre = [0]
  for _, s in pairs:
    pre.append(pre[-1] + s)
  n = len(xs)
  dv = sorted(set(xs))
  if len(dv) < 2:
    return None
  if len(dv) > 30:
    dv = sorted(set(dv[int(i * (len(dv) - 1) / 29)] for i in range(30)))
  best = None
  for i, a in enumerate(dv):
    lo_i = bisect_left(xs, a)
    for b in dv[i:]:
      hi_i = bisect_right(xs, b)
      m = hi_i - lo_i
      if m < 3 or m > 0.9 * n:
        continue
      p = (pre[hi_i] - pre[lo_i]) / m
      if p <= base:
        continue
      sc = (p - base) * sqrt(m)
      if best is None or sc > best[0]:
        best = (sc, a, b, p, m)
  return best


def factors(tbl, idx):
  rows = []
  for i in idx:
    s = smelly(tbl, tbl.rows[i])
    if s is not None:
      rows.append((tbl.rows[i], s))
  if not rows:
    return [], 0
  base = sum(s for _, s in rows) / len(rows)
  out = []
  for c in tbl.cols.x:
    pairs = []
    raw = {}
    for r, s in rows:
      v = num(r[c.at])
      if v is None:
        continue
      pairs.append((v, s))
      raw.setdefault(v, r[c.at])
    if not pairs:
      continue
    b = best_interval(pairs, base)
    if b:
      out.append((b, c, raw))
  out.sort(key=lambda t: -t[0][0])
  return out[:6], base


def main(file, picks=None):
  tbl = Tbl(csv(file))
  idx = range(len(tbl.rows))
  if picks:
    idx = [i for i in picks if 0 <= i < len(tbl.rows)]
  top, base = factors(tbl, idx)
  print("Base smell rate (either LM or FE): %.3f" % base)
  print("Metrics that best separate smelly methods:")
  res = []
  for (sc, a, b, p, m), c, raw in top:
    if a == b:
      v = raw[a]
      res.append({"column": c.name, "value": v})
      print("  %s == %s: smell rate %.3f (n=%d)" % (c.name, v, p, m))
    else:
      lo = int(a) if a == int(a) else a
      hi = int(b) if b == int(b) else b
      res.append({"column": c.name, "lo": lo, "hi": hi})
      print("  %s in [%s, %s]: smell rate %.3f (n=%d)" % (c.name, lo, hi, p, m))
  print("RESULT " + json.dumps({"factors": res}))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], picks)
