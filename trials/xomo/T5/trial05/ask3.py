import sys, json
from ezr import csv, same, adds


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def split_same(a, b):
    if len(a) < 2 or len(b) < 2:
        return True
    return same(sorted(a), sorted(b))


def compare(xs, ys):
    xs = [v for v in xs if v != "?"]
    ys = [v for v in ys if v != "?"]
    return split_same(xs, ys)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) > 2:
        idx = [int(a) for a in sys.argv[2:]]
        rows = [rows[i] for i in idx if 0 <= i < len(rows)]
    ri = header.index("RISKS-")
    si = header.index("SCED")
    vals = sorted(r[si] for r in rows if r[si] != "?")
    med = vals[len(vals) // 2]
    hi = [r[ri] for r in rows if r[si] != "?" and r[si] > med]
    lo = [r[ri] for r in rows if r[si] != "?" and r[si] <= med]
    named = compare(hi, lo)
    mh = adds(hi).mid() if hi else float("nan")
    ml = adds(lo).mid() if lo else float("nan")
    print("Relaxed half (SCED > %s): n=%d mean risk=%.3f" % (med, len(hi), mh))
    print("Other rows: n=%d mean risk=%.3f" % (len(lo), ml))
    print("Risk of relaxed vs other: %s" % ("no real difference (folklore)" if named else "really different"))
    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h = [r[ri] for r in rows if r[ci] == "heads"]
        t = [r[ri] for r in rows if r[ci] == "tails"]
        coin = "SAME" if compare(h, t) else "DIFFERENT"
    print("RESULT " + json.dumps({"named": "SAME" if named else "DIFFERENT", "coin": coin}))


if __name__ == "__main__":
    main()
