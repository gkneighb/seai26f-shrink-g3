import sys, json
from ezr import Tbl, csv, some, srand, the


def strangeness(tbl, rows, k=64):
  srand(the.seed)
  ref = some(rows, k)
  out = {}
  for i, r in rows_enum(rows):
    ds = [tbl.distx(r, o) for o in ref if o is not r]
    out[i] = sum(ds) / max(1, len(ds))
  return out


def rows_enum(rows):
  return list(enumerate(rows))


def main(file, picks):
  tbl = Tbl(csv(file))
  allrows = tbl.rows
  if picks:
    idx = [p for p in picks if 0 <= p < len(allrows)]
  else:
    idx = list(range(len(allrows)))
  srand(the.seed)
  ref = some([allrows[i] for i in idx], 64)
  score = {}
  for i in idx:
    r = allrows[i]
    ds = [tbl.distx(r, o) for o in ref if o is not r]
    score[i] = sum(ds) / max(1, len(ds))
  top = sorted(idx, key=lambda i: (-score[i], i))[:5]
  print("Strangest methods (mean distance over independent columns to a sample of the codebase):")
  for i in top:
    print("row %d  strangeness %.4f  Is_LM+=%s Is_FE+=%s" % (
      i, score[i], allrows[i][-2], allrows[i][-1]))
  print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
  args = sys.argv[1:]
  main(args[0], [int(a) for a in args[1:]])
