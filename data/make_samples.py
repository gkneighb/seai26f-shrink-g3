"""Build the working data files from the untouched MOOT originals in raw/.
Run from the repo root:  python3 data/make_samples.py
Whitespace around names and values is stripped; no values are changed."""
import csv, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261113
JOBS = [("multiLabel.csv", "smells.csv",   None),   # keep all rows
        ("deeparch.csv",   "deeparch.csv", 1000),
        ("xomo_osp2.csv",  "xomo.csv",     1000)]

for src, dst, n in JOBS:
    rows = list(csv.reader(open(os.path.join(HERE, "raw", src))))
    head = [c.strip() for c in rows[0]]
    body = [[c.strip() for c in r] for r in rows[1:]]
    if n:
        random.seed(SEED)
        body = random.sample(body, n)
    with open(os.path.join(HERE, dst), "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([head] + body)
    print(f"{dst}: {len(body)} rows, {len(head)} columns")
