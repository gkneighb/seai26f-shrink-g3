import sys, json
from ezr import csv, Tbl, Num, some, srand, the


def load(path):
  return Tbl(csv(path))


def score_rows(t, k=5, ref_cap=300):
  """Residual of each row's goals vs. goals of its nearest rows in x-space."""
  srand(the.seed)
  rows = t.rows
  ys = t.cols.y
  ny = [[c.norm(r[c.at]) for c in ys] for r in rows]
  idx = {id(r): i for i, r in enumerate(rows)}
  ref = rows if len(rows) <= ref_cap else some(rows, ref_cap)
  scores = []
  for r in rows:
    me = idx[id(r)]
    ds = sorted((t.distx(r, o), idx[id(o)]) for o in ref if o is not r)
    nb = [j for _, j in ds[:k]]
    if not nb:
      scores.append(0)
      continue
    err = 0
    for g in range(len(ys)):
      a = ny[me][g]
      vals = [ny[j][g] for j in nb if ny[j][g] != "?"]
      if a == "?" or not vals:
        continue
      mu = sum(vals) / len(vals)
      err += (a - mu) ** 2
    scores.append((err / max(1, len(ys))) ** 0.5)
  return scores


def main(argv):
  t = load(argv[0])
  scores = score_rows(t)
  order = sorted(range(len(scores)), key=lambda i: -scores[i])
  top = order[:5]
  print("Rows whose goals disagree most with similar plans (strangest first):")
  for i in top:
    print("row %d  strangeness %.3f" % (i, scores[i]))
  for a in argv[1:]:
    try:
      i = int(a)
      print("row %d  strangeness %.3f" % (i, scores[i]))
    except (ValueError, IndexError):
      pass
  print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
  main(sys.argv[1:])
