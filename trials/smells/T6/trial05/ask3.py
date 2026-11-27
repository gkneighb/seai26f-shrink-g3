import sys, json
from ezr import csv, same


def groups(rows, flags):
    a = [r for r, f in zip(rows, flags) if f is True]
    b = [r for r, f in zip(rows, flags) if f is False]
    return a, b


def differ(a, b, goal_ix):
    # DIFFERENT if any goal differs between the groups by all three tests.
    out = {}
    for name, j in goal_ix:
        xs = sorted(r[j] for r in a if isinstance(r[j], (int, float)))
        ys = sorted(r[j] for r in b if isinstance(r[j], (int, float)))
        if len(xs) < 2 or len(ys) < 2:
            out[name] = False
            continue
        out[name] = not same(xs, ys)
    return out


def main(path, only=None):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    goal_ix = [(n, i) for i, n in enumerate(names) if n.endswith(("+", "-"))]
    loc = names.index("LOC_method")
    flags = [r[loc] > 50 if isinstance(r[loc], (int, float)) else None for r in rows]
    a, b = groups(rows, flags)
    named = differ(a, b, goal_ix)
    print("LOC>50: %d rows, others: %d rows" % (len(a), len(b)))
    for n, j in goal_ix:
        xs = [r[j] for r in a if isinstance(r[j], (int, float))]
        ys = [r[j] for r in b if isinstance(r[j], (int, float))]
        ma = sum(xs) / len(xs) if xs else float("nan")
        mb = sum(ys) / len(ys) if ys else float("nan")
        print("%s: mean LOC>50 = %.3f, mean other = %.3f, differ = %s" % (n, ma, mb, named[n]))
    coin = {}
    if "coin" in names:
        c = names.index("coin")
        cf = [True if r[c] == "heads" else (False if r[c] == "tails" else None) for r in rows]
        h, t = groups(rows, cf)
        coin = differ(h, t, goal_ix)
        print("coin heads: %d rows, tails: %d rows" % (len(h), len(t)))
        for n in coin:
            print("%s coin differ = %s" % (n, coin[n]))
    res = {"named": "DIFFERENT" if any(named.values()) else "SAME",
           "coin": "DIFFERENT" if any(coin.values()) else "SAME"}
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
