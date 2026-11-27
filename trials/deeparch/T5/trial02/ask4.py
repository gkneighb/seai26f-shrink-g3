import sys
from ezr import Tbl, Tree, csv


def run(path):
  tbl = Tbl(csv(path))
  rows = tbl.rows
  g = tbl.cols.y[0].at
  Y = lambda r: r[g]
  seen, flagged = [], []
  tree, last, warm, every = None, 0, 20, 10
  for i, r in enumerate(rows):
    if len(seen) >= warm:
      if tree is None or len(seen) - last >= every:
        tree = Tree(tbl, seen, Y)
        last = len(seen)
        ys = sorted(Y(s) for s in seen)
        thr = ys[max(0, len(ys) // 4 - 1)]
      if tree.leaf(tbl, r) <= thr:
        flagged.append(i)
    if r[g] != "?":
      seen.append(r)
  return flagged


def main():
  flagged = run(sys.argv[1])
  print("Flagged %d configs as likely cheap (best quarter)." % len(flagged))
  print("RESULT " + __import__("json").dumps({"flagged": flagged}))


if __name__ == "__main__":
  main()
