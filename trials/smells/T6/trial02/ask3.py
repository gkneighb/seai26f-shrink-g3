import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks


def groups(tbl, picks, test):
  names = tbl.cols.names
  ys = [names.index(n) for n in ("Is_LM+", "Is_FE+") if n in names]
  idx = picks if picks else range(len(tbl.rows))
  a, b = {y: [] for y in ys}, {y: [] for y in ys}
  for i in idx:
    if not 0 <= i < len(tbl.rows):
      continue
    r = tbl.rows[i]
    t = test(r)
    if t is None:
      continue
    for y in ys:
      v = r[y]
      if v == "?" or isinstance(v, str):
        continue
      (a if t else b)[y].append(float(v))
  return names, ys, a, b


def verdict(names, ys, a, b, label):
  diff = False
  for y in ys:
    xs, zs = sorted(a[y]), sorted(b[y])
    if len(xs) < 2 or len(zs) < 2:
      print("%s %s: too few rows (%d vs %d)" % (label, names[y], len(xs), len(zs)))
      continue
    s = same(xs, zs)
    print("%s %s: rate %.3f (n=%d) vs %.3f (n=%d); cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (
      label, names[y], sum(xs) / len(xs), len(xs), sum(zs) / len(zs), len(zs),
      cohen(xs, zs), cliffs(xs, zs), ks(xs, zs), "SAME" if s else "DIFFERENT"))
    if not s:
      diff = True
  return "DIFFERENT" if diff else "SAME"


def main(file, picks=None):
  tbl = Tbl(csv(file))
  names = tbl.cols.names
  out = {}
  if "LOC_method" in names:
    li = names.index("LOC_method")
    def t1(r):
      v = r[li]
      if v == "?" or isinstance(v, str):
        return None
      return v > 50
    n, ys, a, b = groups(tbl, picks, t1)
    out["named"] = verdict(n, ys, a, b, "LOC>50 vs rest:")
  else:
    out["named"] = "SAME"
  if "coin" in names:
    ci = names.index("coin")
    def t2(r):
      v = r[ci]
      if v == "heads": return True
      if v == "tails": return False
      return None
    n, ys, a, b = groups(tbl, picks, t2)
    out["coin"] = verdict(n, ys, a, b, "heads vs tails:")
  else:
    out["coin"] = "SAME"
  if out["named"] == "DIFFERENT":
    print("The data backs the senior dev: methods over 50 lines differ in smell rates from the rest.")
  else:
    print("The data does not show a real difference for the 50-line rule.")
  print("RESULT " + json.dumps(out))


if __name__ == "__main__":
  picks = [int(a) for a in sys.argv[2:]] or None
  main(sys.argv[1], picks)
