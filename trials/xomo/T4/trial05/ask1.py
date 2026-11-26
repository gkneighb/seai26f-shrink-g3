import sys, csv, json

def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows

def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    data = []
    for row in rows:
        v = []
        for i in goals:
            try:
                v.append(float(row[i]))
            except (ValueError, IndexError):
                v.append(None)
        data.append(v)
    n = len(goals)
    cols = []
    for j in range(n):
        vals = [d[j] for d in data if d[j] is not None]
        lo, hi = min(vals), max(vals)
        cols.append((lo, hi if hi > lo else lo + 1))
    scores = []
    for k, d in enumerate(data):
        s = 0.0
        for j in range(n):
            if d[j] is None:
                x = 1.0
            else:
                x = (d[j] - cols[j][0]) / (cols[j][1] - cols[j][0])
            s += x * x
        scores.append((s ** 0.5 / n ** 0.5, k))
    scores.sort()
    best = [k for _, k in scores[:5]]
    print("Top 5 plans (lowest normalized distance to ideal across effort, months, defects, risks):")
    for s, k in scores[:5]:
        print("row", k, "score %.4f" % s, dict(zip([header[i] for i in goals], data[k])))
    print("RESULT " + json.dumps({"best": best}))

if __name__ == "__main__":
    main()
