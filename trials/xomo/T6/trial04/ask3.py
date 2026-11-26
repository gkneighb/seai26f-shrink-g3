import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks, adds, show


def col_index(t, name):
    return t.cols.names.index(name)


def split_vals(rows, goal_at, flags):
    a, b = [], []
    for r, f in zip(rows, flags):
        v = r[goal_at]
        if v == "?" or f is None:
            continue
        (a if f else b).append(v)
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    return ("SAME" if same(a, b) else "DIFFERENT"), (
        cohen(a, b), cliffs(a, b), ks(a, b))


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def main(path):
    t = Tbl(csv(path))
    risk = col_index(t, "RISKS-")
    sced = col_index(t, "SCED")
    sv = [r[sced] for r in t.rows if r[sced] != "?"]
    med = median(sv)
    flags = [None if r[sced] == "?" else r[sced] > med for r in t.rows]
    a, b = split_vals(t.rows, risk, flags)
    named, st = verdict(a, b)

    coin = "SAME"
    cst = None
    if "coin" in t.cols.names:
        ci = col_index(t, "coin")
        cf = []
        for r in t.rows:
            v = str(r[ci]).strip().lower()
            cf.append(True if v == "heads" else False if v == "tails" else None)
        ca, cb = split_vals(t.rows, risk, cf)
        coin, cst = verdict(ca, cb)

    def mean(x):
        return sum(x) / len(x) if x else float("nan")

    print("SCED median = %s" % show(med))
    print("Relaxed (SCED > median): n=%d, median RISKS-=%s, mean=%s" % (
        len(a), show(median(a)) if a else "n/a", show(mean(a))))
    print("Others: n=%d, median RISKS-=%s, mean=%s" % (
        len(b), show(median(b)) if b else "n/a", show(mean(b))))
    if st:
        print("cohen=%s cliffs=%s ks=%s" % tuple(show(x) for x in st))
    if named == "DIFFERENT":
        lower = mean(a) < mean(b)
        print("The groups really differ; relaxed-schedule plans carry %s risk."
              % ("LOWER" if lower else "HIGHER"))
    else:
        print("Any gap in risk is noise: not distinguishable.")
    print("Check (coin heads vs tails): %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
