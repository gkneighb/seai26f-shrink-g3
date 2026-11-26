import sys, json
from ezr import csv, Tbl


def score(tbl, row):
    return sum(float(row[c.at]) for c in tbl.cols.y) / len(tbl.cols.y)


def predict(tbl, row, scores, k=5):
    ds = sorted((tbl.distx(row, r), s) for r, s in zip(tbl.rows, scores))
    top = ds[:k]
    return sum(s for _, s in top) / len(top)


def run(path):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    scores, flagged = [], []
    for n, row in enumerate(src):
        if len(scores) >= 10:
            p = predict(tbl, row, scores)
            q = sorted(scores)[int(0.75 * len(scores))]
            if p > 0 and p >= q:
                flagged.append(n)
        tbl.add(row)
        scores.append(score(tbl, row))
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d likely smelly methods (rows): %s" % (len(flagged), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
