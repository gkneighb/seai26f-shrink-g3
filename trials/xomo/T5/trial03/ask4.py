import sys, json
from ezr import csv, Tbl, keysort

K = 7
WARM = 12


def run(file):
  src = csv(file)
  header = next(src)
  tbl = Tbl([header])
  flagged = []
  for idx, row in enumerate(src):
    n = len(tbl.rows)
    if n >= WARM:
      ds = [tbl.disty(r) for r in tbl.rows]
      srt = sorted(ds)
      thr = srt[max(0, len(srt) // 4 - 1)]
      near = sorted(range(n), key=lambda j: tbl.distx(row, tbl.rows[j]))[:K]
      good = sum(1 for j in near if ds[j] <= thr)
      if good * 2 >= K:
        flagged.append(idx)
    tbl.add(row)
  return flagged, idx + 1 if 'idx' in dir() else 0


def main():
  flagged, total = run(sys.argv[1])
  print("Flagged %d of %d plans as likely top-quarter: %s"
        % (len(flagged), total, flagged))
  print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
  main()
