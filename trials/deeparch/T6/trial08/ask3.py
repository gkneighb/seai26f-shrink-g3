import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks, adds


def split(tbl, col, test, goal):
    at = tbl.cols.names.index(col)
    a, b = [], []
    for r in tbl.rows:
        y = r[goal.at]
        if y == "?" or not isinstance(y, (int, float)):
            continue
        (a if test(r[at]) else b).append(y)
    return sorted(a), sorted(b)


def verdict(label, a, b):
    if len(a) < 2 or len(b) < 2:
        print("%s: not enough rows in a group (%d vs %d) -> SAME"
              % (label, len(a), len(b)))
        return "SAME"
    s = same(a, b)
    print("%s: n=%d vs %d, mean %.2f vs %.2f, cohen=%.3f cliffs=%.3f ks=%.3f -> %s"
          % (label, len(a), len(b), adds(a).mu, adds(b).mu,
             cohen(a, b), cliffs(a, b), ks(a, b),
             "SAME" if s else "DIFFERENT"))
    return "SAME" if s else "DIFFERENT"


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    names = tbl.cols.names
    out = {"named": "SAME", "coin": "SAME"}
    if "batch_size" in names:
        a, b = split(tbl, "batch_size", lambda v: v == 1, goal)
        out["named"] = verdict("batch_size==1 vs others (%s)" % goal.name, a, b)
    if "coin" in names:
        a, b = split(tbl, "coin", lambda v: v == "heads", goal)
        out["coin"] = verdict("coin heads vs tails", a, b)
    if out["named"] == "DIFFERENT":
        print("The data agrees: batch size 1 rows have a really different bill.")
    else:
        print("The data does not show a real batch-size effect on the bill.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
