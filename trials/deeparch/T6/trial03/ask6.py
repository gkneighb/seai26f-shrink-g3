import sys, json
from ezr import Tbl, csv
from ask2 import isnum, spans, predict


def load(file):
    return Tbl(csv(file))


def mean(v):
    return sum(v) / len(v) if v else 0.0


def sd(v):
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def local_mean(pairs, v):
    """Mean bill of rows whose column value is near v."""
    if not pairs:
        return 0.0
    if isnum(v) and all(isnum(p[0]) for p in pairs):
        k = max(5, len(pairs) // 10)
        near = sorted(pairs, key=lambda p: abs(p[0] - v))[:k]
        return mean([b for _, b in near])
    same = [b for x, b in pairs if x == v]
    return mean(same) if same else mean([b for _, b in pairs])


def bill_of(t, row, train, sp, y):
    v = row[y.at]
    if isnum(v):
        return v
    return predict(t, sp, train, row, y)


def analyse(t, a, b):
    y = t.cols.y[0]
    ra, rb = t.rows[a], t.rows[b]
    train = [r for r in t.rows if isnum(r[y.at])]
    sp = spans(t, train or t.rows)
    ba, bb = bill_of(t, ra, train, sp, y), bill_of(t, rb, train, sp, y)
    better = "a" if ba <= bb else "b"
    rg, rw = (ra, rb) if better == "a" else (rb, ra)
    bills = [r[y.at] for r in train]
    s = sd(bills) or 1.0
    favour, other = [], []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        pairs = [(r[c.at], r[y.at]) for r in train
                 if r[c.at] != "?" and isnum(r[y.at])]
        mg = local_mean(pairs, rg[c.at]) if rg[c.at] != "?" else mean(bills)
        mw = local_mean(pairs, rw[c.at]) if rw[c.at] != "?" else mean(bills)
        eff = (mw - mg) / s
        item = (eff, c.name, va, vb)
        (favour if eff > 0 else other).append(item)
    favour.sort(key=lambda p: -p[0])
    other.sort(key=lambda p: -p[0])
    chosen = favour[:5] if favour else other[:3]
    return better, ba, bb, chosen, y


def main(argv):
    t = load(argv[0])
    a, b = int(argv[1]), int(argv[2])
    better, ba, bb, chosen, y = analyse(t, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    bw, bl = (ba, bb) if better == "a" else (bb, ba)
    print("Recommendation: launch row %d, not row %d." % (win, lose))
    print("Expected %s: row %d = %.4g vs row %d = %.4g (%.1f%% cheaper)."
          % (y.name, win, bw, lose, bl,
             100 * (bl - bw) / bl if bl else 0.0))
    print("Settings that differ and the history says drive the bill:")
    reasons = []
    for eff, name, va, vb in chosen:
        print("  %s: row %d = %s, row %d = %s (similar past runs differ by %.2f sd)"
              % (name, a, va, b, vb, eff))
        reasons.append({"column": name, "a": va, "b": vb})
    if not reasons:
        print("  no differing setting stands out in the history.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1:])
