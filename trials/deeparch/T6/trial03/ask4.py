import sys, json
from ezr import Tbl, csv
from ask2 import isnum, predict


def load(file):
    return Tbl(csv(file))


def update_spans(t, sp, row):
    for c in t.cols.x:
        v = row[c.at]
        if isnum(v):
            lo, hi = sp.get(c.at, (v, v))
            sp[c.at] = (min(lo, v), max(hi, v))


def stream(t, warm=8, q=0.3, k=5):
    y = t.cols.y[0]
    sp, train, bills, flagged = {}, [], [], []
    for i, r in enumerate(t.rows):
        if len(train) >= warm:
            thr = sorted(bills)[int(q * (len(bills) - 1))]
            g = predict(t, sp, train, r, y, k)
            if g <= thr:
                flagged.append(i)
        update_spans(t, sp, r)
        v = r[y.at]
        if isnum(v):
            train.append(r)
            bills.append(v)
    return flagged


def main(argv):
    t = load(argv[0])
    flagged = stream(t)
    y = t.cols.y[0]
    print("Streamed %d configs; flagged %d as likely cheap (low %s)."
          % (len(t.rows), len(flagged), y.name))
    for i in flagged:
        r = t.rows[i]
        desc = ", ".join("%s=%s" % (c.name, r[c.at]) for c in t.cols.x)
        print("row %d: %s" % (i, desc))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1:])
