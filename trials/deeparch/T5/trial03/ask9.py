import sys
from ezr import Tbl, csv, Num


def load(file):
  return Tbl(csv(file))


def numeric_x(t):
  """x columns as min-max scaled numbers (None where missing)."""
  cols = [c for c in t.cols.x]
  spans = []
  for c in cols:
    vs = [r[c.at] for r in t.rows
          if isinstance(r[c.at], (int, float)) and not isinstance(r[c.at], bool)]
    lo, hi = (min(vs), max(vs)) if vs else (0, 1)
    spans.append((lo, (hi - lo) or 1))
  X = []
  for r in t.rows:
    v = []
    for c, (lo, sp) in zip(cols, spans):
      x = r[c.at]
      v.append((x - lo) / sp if isinstance(x, (int, float)) else None)
    X.append(v)
  return X


def dist(a, b):
  d = 0
  for p, q in zip(a, b):
    d += 1 if p is None or q is None else (p - q) ** 2
  return d ** 0.5


def residuals(t, k=7):
  yc = t.cols.y[0]
  X = numeric_x(t)
  ys = [r[yc.at] for r in t.rows]
  ok = [i for i, y in enumerate(ys) if isinstance(y, (int, float))]
  sd = Num()
  for i in ok: sd.add(ys[i])
  scale = sd.div() or 1
  out = {}
  for i in ok:
    near = sorted((dist(X[i], X[j]), j) for j in ok if j != i)[:k]
    vals = sorted(ys[j] for _, j in near)
    med = vals[len(vals) // 2]
    out[i] = (abs(ys[i] - med) / scale, ys[i], med)
  return out


def main(file, only=None):
  t = load(file)
  res = residuals(t)
  cand = [i for i in res if only is None or i in only]
  cand.sort(key=lambda i: -res[i][0])
  top = cand[:5]
  print("Rows whose bill is least explained by their settings "
        "(vs. median of 7 nearest-setting runs):")
  print("row  score  bill  expected")
  for i in top:
    s, y, m = res[i]
    print("%d  %.3f  %.4g  %.4g" % (i, s, y, m))
  import json
  print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
  only = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], only)
