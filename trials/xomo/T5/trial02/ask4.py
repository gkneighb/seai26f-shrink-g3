import sys, json
from ezr import csv, Tbl, some, keysort


def run(path, only=None):
  src = csv(path)
  header = next(src)
  tbl = Tbl([header])
  flagged = []
  warm, cap, k = 20, 300, 5
  for i, row in enumerate(src):
    if len(tbl.rows) >= warm:
      pool = some(tbl.rows, cap)
      pool = [r for r in pool if all(r[y.at] != "?" for y in tbl.cols.y)]
      if len(pool) >= warm:
        ys = [(tbl.disty(r), r) for r in pool]
        d = sorted(v for v, _ in ys)
        thr = d[max(0, len(d) // 4 - 1)]
        near = keysort(ys, lambda p: tbl.distx(p[1], row))[:k]
        pred = sum(v for v, _ in near) / len(near)
        if pred <= thr:
          flagged.append(i)
    tbl.add(row)
  if only:
    s = set(only)
    flagged = [f for f in flagged if f in s]
  return flagged


def main():
  path = sys.argv[1]
  only = [int(a) for a in sys.argv[2:]] or None
  flagged = run(path, only)
  print("Flagged %d plans as likely among the best quarter: %s"
        % (len(flagged), flagged))
  print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
  main()
