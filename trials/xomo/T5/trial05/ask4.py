import sys, json
from ezr import csv, Tbl, some, srand, the


def run(path):
  src = list(csv(path))
  tbl = Tbl([src[0]])
  rows = src[1:]
  hist = []      # (row, disty)
  ds = []
  flagged = []
  warm, k, cap = 15, 5, 300
  srand(the.seed)
  for idx, row in enumerate(rows):
    if len(hist) >= warm:
      pool = hist if len(hist) <= cap else some(hist, cap)
      near = sorted(pool, key=lambda h: tbl.distx(row, h[0]))[:k]
      pred = sum(h[1] for h in near) / len(near)
      srt = sorted(ds)
      thr = srt[int(0.3 * (len(srt) - 1))]
      if pred <= thr:
        flagged.append(idx)
    tbl.add(row)
    try:
      d = tbl.disty(row)
      hist.append((row, d))
      ds.append(d)
    except Exception:
      pass
  print("rows seen:", len(rows), "flagged as likely top quarter:", len(flagged))
  print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
  run(sys.argv[1])
