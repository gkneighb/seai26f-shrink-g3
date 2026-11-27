import sys, json
from ezr import Tbl, csv


def dscore(tbl, row):
  vals = []
  for y in tbl.cols.y:
    v = row[y.at]
    if v == "?" or isinstance(v, str):
      return None
    vals.append(float(v))
  if not vals:
    return None
  return sum(1 - v for v in vals) / len(vals)


def decide(tbl, hist, row, k=7, window=400, warm=10):
  """hist: list of (row, d) for earlier rows with known goals."""
  if len(hist) < warm:
    return False
  ds = sorted(d for _, d in hist)
  n = len(ds)
  thr = ds[int(0.25 * n)]
  top_le = sum(1 for d in ds if d <= thr)
  strict = top_le > 0.4 * n
  if strict:
    if not any(d < thr for d in ds):
      return False
  def is_top(d):
    return d < thr if strict else d <= thr
  recent = hist[-window:]
  near = sorted(recent, key=lambda p: tbl.distx(row, p[0]))[:k]
  frac = sum(1 for _, d in near if is_top(d)) / len(near)
  return frac >= 0.5


def main(file, picks=None):
  src = csv(file)
  header = next(src)
  tbl = Tbl([header])
  hist = []
  flagged = []
  i = 0
  for row in src:
    # decide before goals are used
    if decide(tbl, hist, row):
      flagged.append(i)
    tbl.add(row)
    d = dscore(tbl, row)
    if d is not None:
      hist.append((row, d))
    i += 1
  print("Flagged %d of %d arriving methods as likely worst offenders "
        "(row numbers from 0):" % (len(flagged), i))
  print(" ".join(str(f) for f in flagged))
  print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
  main(sys.argv[1])
