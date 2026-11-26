import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    vals = []
    for n, row in enumerate(rows):
        if len(row) <= goal:
            continue
        v = row[goal].strip()
        if v == "?" or v == "":
            continue
        try:
            vals.append((float(v), n))
        except ValueError:
            continue
    vals.sort()
    print("Cheapest past training configs (lowest bill):")
    for v, n in vals[:10]:
        desc = ", ".join(
            f"{header[i]}={rows[n][i]}"
            for i in range(len(header))
            if i != goal and i not in ignore and i < len(rows[n])
        )
        print(f"row {n}: bill={v} | {desc}")
    if vals:
        s = sorted(x for x, _ in vals)
        print(f"median bill: {s[len(s)//2]}, min: {s[0]}, max: {s[-1]}")
    best = [n for _, n in vals[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
