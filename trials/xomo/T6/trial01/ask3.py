import sys
import json
from ezr import Tbl, csv, same


def split_by(tbl, header, pred):
    names = header
    ri = [c.at for c in tbl.cols.y if c.name == "RISKS-"][0]
    return ri


def judge(a, b):
    a, b = sorted(a), sorted(b)
    if not a or not b:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def main(path, picks=None):
    rows = list(csv(path))
    header = rows[0]
    tbl = Tbl(iter(rows))
    data = tbl.rows
    ri = header.index("RISKS-")
    si = header.index("SCED")
    out = {}

    sv = [r[si] for r in data if r[si] != "?"]
    m = median(sv)
    hi = [r[ri] for r in data if r[si] != "?" and r[si] > m and r[ri] != "?"]
    lo = [r[ri] for r in data if r[si] != "?" and r[si] <= m and r[ri] != "?"]
    out["named"] = judge(hi, lo)
    mh = sum(hi) / len(hi) if hi else float("nan")
    ml = sum(lo) / len(lo) if lo else float("nan")
    print("SCED above median (%s): n=%d mean RISKS=%.3f" % (m, len(hi), mh))
    print("SCED at/below median: n=%d mean RISKS=%.3f" % (len(lo), ml))
    print("Relaxed vs rest:", out["named"])

    if "coin" in header:
        ci = header.index("coin")
        h = [r[ri] for r in data if r[ci] == "heads" and r[ri] != "?"]
        t = [r[ri] for r in data if r[ci] == "tails" and r[ri] != "?"]
        out["coin"] = judge(h, t)
    else:
        out["coin"] = "SAME"
    print("Coin check:", out["coin"])
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
