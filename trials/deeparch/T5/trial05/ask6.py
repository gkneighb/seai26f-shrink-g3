import sys, json
from ezr import Tbl, csv, Num, least, huge


def raw_rows(file):
  out = []
  with open(file, encoding="utf-8-sig") as f:
    for line in f:
      l = line.split("%")[0].strip()
      if l != "":
        out.append([s.strip() for s in l.split(",")])
  return out[1:]


def tok(s):
  try:
    float(s)
    return s
  except ValueError:
    return json.dumps(s)


def main(file, a, b):
  tbl = Tbl(csv(file))
  raw = raw_rows(file)
  ra, rb = tbl.rows[a], tbl.rows[b]
  Y = tbl.Y()
  da, db = Y(ra), Y(rb)
  win = "a" if da <= db else "b"
  names = tbl.cols.names
  goal = tbl.cols.y[0]
  scored = []
  for c in tbl.cols.x:
    if ra[c.at] == rb[c.at]:
      continue
    best = least()
    tbl.cuts(tbl.rows, c, Y, Num, best)
    r = best()
    scored.append((r[0] if r else huge, c.at))
  scored.sort()
  top = [at for _, at in scored[:3]]
  print("Row a (%d): %s = %s, distance to heaven %.3f" % (a, goal.name, raw[a][goal.at], da))
  print("Row b (%d): %s = %s, distance to heaven %.3f" % (b, goal.name, raw[b][goal.at], db))
  print("Launch config %s: it has the lower training bill (%s vs %s)." % (
    win, raw[a if win == "a" else b][goal.at], raw[b if win == "a" else a][goal.at]))
  print("Main differing settings, ranked by how strongly they explain bill across all runs:")
  for at in top:
    print("  %s: a=%s b=%s" % (names[at], raw[a][at], raw[b][at]))
  reasons = ", ".join('{"column": %s, "a": %s, "b": %s}' % (
    json.dumps(names[at]), tok(raw[a][at]), tok(raw[b][at])) for at in top)
  print('RESULT {"better": "%s", "reasons": [%s]}' % (win, reasons))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
