import sys, json
from ezr import Tbl, csv

HOT = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
       "NOLV_method", "FANOUT_method", "CFNAMM_method", "FDP_method"]
BUDGET = 12


def num(v):
  if v == "?" or isinstance(v, (str, bool)):
    return None
  return float(v)


def heuristic(tbl):
  """Rank rows from x columns only (goals are hidden)."""
  names = tbl.cols.names
  n = len(tbl.rows)
  tot = [0.0] * n
  for h in HOT:
    if h not in names:
      continue
    at = names.index(h)
    vals = [num(r[at]) for r in tbl.rows]
    order = sorted((i for i in range(n) if vals[i] is not None),
                   key=lambda i: vals[i])
    for rk, i in enumerate(order):
      tot[i] += rk / max(1, len(order) - 1)
  if "LAA_method" in names:
    at = names.index("LAA_method")
    vals = [num(r[at]) for r in tbl.rows]
    order = sorted((i for i in range(n) if vals[i] is not None),
                   key=lambda i: vals[i])
    for rk, i in enumerate(order):
      tot[i] += 0.5 * (1 - rk / max(1, len(order) - 1))
  return tot


def main(file):
  rows = list(csv(file))
  header, data = rows[0], rows[1:]
  yat = [i for i, s in enumerate(header) if s.endswith(("+", "-"))]
  truth = [[r[a] for a in yat] for r in data]
  hidden = []
  for r in data:
    r = list(r)
    for a in yat:
      r[a] = "?"
    hidden.append(r)
  tbl = Tbl([header] + hidden)
  tot = heuristic(tbl)
  order = sorted(range(len(data)), key=lambda i: (-tot[i], i))
  labelled = order[:BUDGET]
  smell = {}
  for i in labelled:
    vals = [num(v) or 0.0 for v in truth[i]]
    smell[i] = sum(vals)
  hits = sorted((i for i in labelled if smell[i] > 0),
                key=lambda i: (-smell[i], -tot[i], i))
  picks = list(hits)
  for i in order:
    if len(picks) >= 12:
      break
    if i not in picks and i not in smell:
      picks.append(i)
  for i in order:
    if len(picks) >= 12:
      break
    if i not in picks:
      picks.append(i)
  print("Deep-review these %d methods (row numbers from 0), best first:" % len(picks))
  print(" ".join(map(str, picks)))
  print("Goals were looked at for %d rows; %d of them smelly." % (len(labelled), len(hits)))
  print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
  main(sys.argv[1])
