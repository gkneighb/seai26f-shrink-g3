import sys, json
from ezr import csv, Tbl, Tree, keysort, srand, the


def load(file):
  rows = list(csv(file))
  return rows[0], rows[1:]


def run(file):
  srand(the.seed)
  header, data = load(file)
  t0 = Tbl([header])
  ys = [c.at for c in t0.cols.y]
  xs = [c.at for c in t0.cols.x]
  secret = {}
  masked = []
  for r in data:
    key = tuple(r[a] for a in xs)
    secret.setdefault(key, [r[a] for a in ys])
    m = list(r)
    for a in ys: m[a] = "?"
    masked.append(m)
  tbl = Tbl([header] + masked)
  tbl.model = lambda x, n: secret[tuple(x)]
  lab = tbl.acquirer(the.budget)
  lab = lab[:the.budget]
  ids = {id(r): i for i, r in enumerate(masked)}
  labelled = [ids[id(r)] for r in lab]
  lab = keysort(lab, tbl.Y())
  t = Tree(tbl, lab)
  seen = set(labelled)
  rest = [r for r in masked if ids[id(r)] not in seen]
  rest = keysort(rest, lambda r: t.leaf(tbl, r))
  picks = [ids[id(r)] for r in lab[:4]]
  picks += [ids[id(r)] for r in rest[:the.budget - len(picks)]]
  picks = picks[:the.budget]
  print("Plans to send for full cost review (best first):", picks)
  print("Goals were examined for only these rows:", labelled)
  print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
  run(sys.argv[1])
