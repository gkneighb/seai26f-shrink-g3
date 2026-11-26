import sys
from ezr import Tbl, Tree, csv, keysort, srand, the


def load(path):
  rows = list(csv(path))
  head, data = rows[0], rows[1:]
  ys = [i for i, s in enumerate(head) if s.endswith(("+", "-"))]
  xs = [i for i, s in enumerate(head)
        if not s.endswith(("+", "-")) and s[-1:] != "X"]
  truth = {}
  for r in data:
    truth.setdefault(tuple(r[i] for i in xs), [r[i] for i in ys])
    for i in ys:
      r[i] = "?"          # goals are hidden until labelled
  return head, data, truth


def main(path):
  srand(the.seed)
  head, data, truth = load(path)
  tbl = Tbl([head] + data)
  tbl.model = lambda x, n: truth[tuple(x)]
  yat = [c.at for c in tbl.cols.y]
  known = lambda r: r[yat[0]] != "?"

  lab = tbl.acquirer(8)
  tree = Tree(tbl, lab)
  rest = [r for r in tbl.rows if not known(r)]
  top = keysort(rest, lambda r: tree.leaf(tbl, r))[:12 - sum(map(known, tbl.rows))]
  for r in top:
    tbl.disty(r)

  labelled = [r for r in tbl.rows if known(r)]
  assert len(labelled) <= 12
  picks = keysort(labelled, tbl.Y())
  idx = {id(r): i for i, r in enumerate(data)}
  lab_ids = [idx[id(r)] for r in tbl.rows if known(r)]
  pick_ids = [idx[id(r)] for r in picks][:12]
  print("Send these plans for cost review, best first:", pick_ids)
  import json
  print("RESULT " + json.dumps({"labelled": lab_ids, "picks": pick_ids}))


if __name__ == "__main__":
  main(sys.argv[1])
