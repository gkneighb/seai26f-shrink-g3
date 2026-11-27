import sys, json
from ezr import Tbl, csv, same, adds


def col(t, name):
    return t.cols.names.index(name)


def risks(rows, ri, pick):
    return sorted(r[ri] for r in rows
                  if pick(r) and isinstance(r[ri], (int, float)))


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def describe(label, a, b):
    ma, mb = adds(a), adds(b)
    print("%s: n=%d mean risk=%.4f | other n=%d mean risk=%.4f"
          % (label, ma.n, ma.mu, mb.n, mb.mu))


def main(path, args):
    t = Tbl(csv(path))
    rows = t.rows
    ri = col(t, "RISKS-")
    si = col(t, "SCED")
    ci = col(t, "coin")

    sv = sorted(r[si] for r in rows if isinstance(r[si], (int, float)))
    med = sv[len(sv) // 2]
    num = lambda r: isinstance(r[si], (int, float))
    hi = risks(rows, ri, lambda r: num(r) and r[si] > med)
    lo = risks(rows, ri, lambda r: num(r) and r[si] <= med)
    named = verdict(hi, lo)

    h = risks(rows, ri, lambda r: r[ci] == "heads")
    tl = risks(rows, ri, lambda r: r[ci] == "tails")
    coin = verdict(h, tl)

    print("SCED median = %s" % med)
    describe("SCED above median", hi, lo)
    print("Relaxed vs other plans on risk: %s" % named)
    describe("coin heads", h, tl)
    print("Coin check: %s" % coin)
    if named == "DIFFERENT":
        print("The relaxed-schedule half really differs in risk.")
    else:
        print("Any gap in risk between relaxed and other plans is noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
