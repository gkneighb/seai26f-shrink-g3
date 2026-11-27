import sys, json
from ezr import csv, Tbl, Num


def load(path):
  src = list(csv(path))
  src[0] = [h + "X" if h == "DATA" else h for h in src[0]]
  return Tbl(src)


def scores(tbl, k=5, cap=400):
  rows = tbl.rows
  n = len(rows)
  ys = tbl.cols.y
  idx = list(range(n))
  if n > cap:
    step = n / cap
    pool = sorted({int(i * step) for i in range(cap)})
  else:
    pool = idx
  norm = []
  for r in rows:
    norm.append([y.norm(r[y.at]) if r[y.at] != "?" else None for y in ys])
  out = []
  for i in idx:
    ds = []
    for j in pool:
      if j != i:
        ds.append((tbl.distx(rows[i], rows[j]), j))
    ds.sort()
    nb = [j for _, j in ds[:k]]
    s = 0
    for g in range(len(ys)):
      v = norm[i][g]
      ref = [norm[j][g] for j in nb if norm[j][g] is not None]
      if v is None or not ref:
        continue
      s += abs(v - sum(ref) / len(ref))
    out.append((s, i))
  return out


def main():
  tbl = load(sys.argv[1])
  sc = scores(tbl)
  order = sorted(sc, key=lambda t: (-t[0], t[1]))
  top = order[:5]
  print("Rows whose goals disagree most with those of similar plans:")
  for s, i in top:
    print("row %d  strangeness %.3f" % (i, s))
  print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
  main()
