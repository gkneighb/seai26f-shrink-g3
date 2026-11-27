import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    vals = []
    for n, r in enumerate(rows):
        if len(r) <= goal:
            continue
        v = r[goal].strip()
        if v == "?" or v == "":
            continue
        try:
            vals.append((float(v), n))
        except ValueError:
            continue
    vals.sort()
    if len(sys.argv) > 2:
        pass
    nums = [v for v, _ in vals]
    k = len(nums)
    if k:
        mean = sum(nums) / k
        med = nums[k // 2]
        print(f"{k} rows with a bill; mean {mean:.4g}, median {med:.4g}, min {nums[0]:.4g}")
    top = vals[:5]
    print("Cheapest configs (row, bill):")
    for v, n in top:
        print(f"  row {n}: {v:.6g}")
    print("RESULT " + json.dumps({"best": [n for _, n in top]}))


if __name__ == "__main__":
    main()
