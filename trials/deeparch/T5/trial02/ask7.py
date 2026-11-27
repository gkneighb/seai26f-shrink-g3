import sys, json
from ezr import Tbl, csv, keysort, the, srand


def load(file):
  src = list(csv(file))
  header, data = src[0], src[1:]
  ycols = [i for i, h in enumerate(header)
           if isinstance(h, str) and h.endswith(("+", "-"))]
  truth = [[r[i] for i in ycols] for r in data]
  masked = []
  for r in data:
    r = list(r)
    for i in ycols:
      r[i] = "?"          # goals stay hidden until labelled
    masked.append(r)
  return header, masked, truth


def main(file, budget=12):
  header, rows, truth = load(file)
  tbl = Tbl([header] + rows)
  pos = {id(r): i for i, r in enumerate(tbl.rows)}
  labelled = []

  def label(row):
    i = pos[id(row)]
    if i not in labelled:
      if len(labelled) >= budget:
        raise RuntimeError("label budget exceeded")
      labelled.append(i)
    for j, y in enumerate(tbl.cols.y):
      row[y.at] = y.add(truth[i][j])
    return row

  tbl.label = label
  tbl.model = True
  srand(the.seed)
  tbl.acquirer(budget)

  def cost(i):
    v = truth[i][0]
    return v if isinstance(v, (int, float)) else float("inf")

  picks = sorted(labelled, key=cost)
  if len(picks) < budget:
    best = tbl.rows[picks[0]] if picks else tbl.rows[0]
    rest = [i for i in range(len(tbl.rows)) if i not in set(picks)]
    rest = keysort(rest, lambda i: tbl.distx(tbl.rows[i], best))
    picks += rest[:budget - len(picks)]

  print("Rows to train this week (best first):", picks)
  if labelled:
    print("Cheapest bill seen among labelled runs: row %d, %s"
          % (picks[0], truth[picks[0]][0] if picks[0] in labelled else "?"))
  print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
  main(sys.argv[1])
