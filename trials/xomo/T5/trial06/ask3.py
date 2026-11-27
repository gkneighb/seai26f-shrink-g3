import sys, json
from ezr import csv, same


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def compare(vals_a, vals_b):
    a = sorted(vals_a)
    b = sorted(vals_b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def main(path):
    header, rows = load(path)
    ri = header.index("RISKS-")
    si = header.index("SCED")
    vals = [r[si] for r in rows if r[si] != "?"]
    sv = sorted(vals)
    med = sv[len(sv) // 2]
    if len(sv) % 2 == 0:
        med = (sv[len(sv) // 2 - 1] + sv[len(sv) // 2]) / 2
    hi, lo = [], []
    for r in rows:
        if r[ri] == "?" or r[si] == "?":
            continue
        (hi if r[si] > med else lo).append(r[ri])
    named = compare(hi, lo)
    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h = [r[ri] for r in rows if r[ri] != "?" and r[ci] == "heads"]
        t = [r[ri] for r in rows if r[ri] != "?" and r[ci] == "tails"]
        coin = compare(h, t)
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    print("Relaxed schedule (SCED > %s): n=%d, mean risk=%.3f" % (med, len(hi), mean(hi)))
    print("Other rows: n=%d, mean risk=%.3f" % (len(lo), mean(lo)))
    print("Relaxed vs other plans: %s" % named)
    print("Coin check (heads vs tails): %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
