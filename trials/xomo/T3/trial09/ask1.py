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
    ign = {i for i, h in enumerate(header) if h.endswith("X")}
    n = len(rows)
    vals = []
    for row in rows:
        v = []
        for g in goals:
            try:
                v.append(float(row[g]))
            except (ValueError, IndexError):
                v.append(None)
        vals.append(v)
    # normalize each goal to 0..1
    mins, maxs = [], []
    for k in range(len(goals)):
        col = [v[k] for v in vals if v[k] is not None]
        mins.append(min(col))
        maxs.append(max(col))
    scores = []
    for i, v in enumerate(vals):
        s = 0.0
        for k, x in enumerate(v):
            if x is None:
                d = 1.0
            else:
                rng = maxs[k] - mins[k]
                d = (x - mins[k]) / rng if rng else 0.0
            s += d * d
        scores.append((s / len(goals)) ** 0.5)
    order = sorted(range(n), key=lambda i: scores[i])
    best = order[:5]
    print("Best plans (lowest normalized distance to ideal on",
          [header[g] for g in goals], "):")
    for i in best:
        print("row", i, "score %.4f" % scores[i],
              {header[g]: rows[i][g] for g in goals})
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
