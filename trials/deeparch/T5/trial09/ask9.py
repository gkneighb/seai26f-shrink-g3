import sys, json
from ezr import Tbl, csv, some, srand


def score_rows(tbl, k=5, cap=1500):
  rows = tbl.rows
  yc = tbl.cols.y[0].at
  ok = [j for j, r in enumerate(rows) if r[yc] != "?"]
  ys = [rows[j][yc] for j in ok]
  n = len(ys)
  mu = sum(ys) / max(n, 1)
  sd = (sum((y - mu) ** 2 for y in ys) / max(n - 1, 1)) ** 0.5 or 1.0
  pool = ok if len(ok) <= cap else sorted(
      j for j in some(ok, cap))
  scores = [0.0] * len(rows)
  for j in ok:
    r = rows[j]
    ds = []
    for m in pool:
      if m == j: continue
      ds.append((tbl.distx(r, rows[m]), m))
    ds.sort()
    near = ds[:k]
    w = [1 / (d + 1e-3) for d, _ in near]
    pred = sum(wi * rows[m][yc] for wi, (_, m) in zip(w, near)) / sum(w)
    scores[j] = abs(r[yc] - pred) / sd
  return scores


def main():
  tbl = Tbl(csv(sys.argv[1]))
  scores = score_rows(tbl)
  order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
  top = order[:5]
  print("Rows whose bill fits their settings worst "
        "(distance from the bill of similar runs, in sd units):")
  for j in top:
    print("row %d  bill=%s  strangeness=%.3f"
          % (j, tbl.rows[j][tbl.cols.y[0].at], scores[j]))
  for a in sys.argv[2:]:
    try:
      j = int(a)
      print("row %d strangeness=%.3f" % (j, scores[j]))
    except (ValueError, IndexError):
      pass
  print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
  main()
