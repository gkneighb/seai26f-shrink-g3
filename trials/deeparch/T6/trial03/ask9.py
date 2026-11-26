import sys, json
from ezr import Tbl, csv
from ask2 import isnum, spans, predict


def load(file):
    return Tbl(csv(file))


def residuals(t, cand=None, k=5):
    y = t.cols.y[0]
    idx = [i for i, r in enumerate(t.rows) if isnum(r[y.at])]
    train = [t.rows[i] for i in idx]
    sp = spans(t, train or t.rows)
    bills = sorted(r[y.at] for r in train)
    out = []
    for pos, i in enumerate(idx):
        if cand is not None and i not in cand:
            continue
        rest = train[:pos] + train[pos + 1:]
        g = predict(t, sp, rest, t.rows[i], y, k)
        actual = t.rows[i][y.at]
        out.append((abs(actual - g), i, actual, g))
    out.sort(key=lambda p: (-p[0], p[1]))
    return out


def main(argv):
    t = load(argv[0])
    cand = None
    if len(argv) > 1:
        cand = {int(a) for a in argv[1:] if a.lstrip("-").isdigit()}
    y = t.cols.y[0]
    out = residuals(t, cand)
    top = out[:5]
    print("Runs whose %s is least explained by their settings "
          "(actual vs. what the %d nearest other runs predict):" % (y.name, 5))
    for res, i, a, g in top:
        r = t.rows[i]
        desc = ", ".join("%s=%s" % (c.name, r[c.at]) for c in t.cols.x)
        print("row %d: actual=%.4g expected=%.4g off by %.4g | %s"
              % (i, a, g, res, desc))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1:])
