import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def median_bill(tbl):
    y = tbl.cols.y[0]
    vals = sorted(r[y.at] for r in tbl.rows if r[y.at] != "?")
    return vals[len(vals) // 2]


def col_sd(tbl, c):
    vals = [r[c.at] for r in tbl.rows if isnum(r[c.at])]
    if len(vals) < 2:
        return 1.0
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return sd or 1.0


def diffs(tbl, row, other, sds):
    out = []
    cost = 0.0
    for c in tbl.cols.x:
        a, b = row[c.at], other[c.at]
        if a == b or b == "?":
            continue
        if isnum(a) and isnum(b):
            cost += abs(a - b) / sds[c.at]
        else:
            cost += 1.0
        out.append(c)
    return out, cost


def smallest_change(tbl, i):
    y = tbl.cols.y[0]
    med = median_bill(tbl)
    row = tbl.rows[i]
    if row[y.at] != "?" and row[y.at] <= med:
        return med, {}, None
    sds = {c.at: col_sd(tbl, c) for c in tbl.cols.x}
    best = None
    for j, r in enumerate(tbl.rows):
        if j == i or r[y.at] == "?" or not r[y.at] < med:
            continue
        cols, cost = diffs(tbl, row, r, sds)
        key = (len(cols), cost, j)
        if best is None or key < best[0]:
            best = (key, j, cols)
    if best is None:
        return med, {}, None
    _, j, cols = best
    other = tbl.rows[j]
    return med, {c.name: other[c.at] for c in cols}, j


def main():
    tbl = load(sys.argv[1])
    i = int(sys.argv[2])
    y = tbl.cols.y[0]
    row = tbl.rows[i]
    med, changes, j = smallest_change(tbl, i)
    print("Row %d bill: %s; typical (median) bill: %s" % (i, row[y.at], med))
    if j is None and not changes:
        if row[y.at] != "?" and row[y.at] <= med:
            print("This config is already at or under the typical bill; no change needed.")
        else:
            print("No past run under the typical bill was found to learn from.")
    else:
        print("Smallest change found: make it match past run row %d (bill %s, under %s):"
              % (j, tbl.rows[j][y.at], med))
        for k, v in changes.items():
            c = tbl.cols.names.index(k)
            print("  %s: %s -> %s" % (k, row[c], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
