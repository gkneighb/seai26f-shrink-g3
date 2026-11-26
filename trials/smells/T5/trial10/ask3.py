import sys
from ezr import csv, same


def load(path, only=None):
    it = csv(path)
    head = next(it)
    rows = list(it)
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return head, rows


def split(rows, test):
    a, b = [], []
    for r in rows:
        t = test(r)
        if t is None:
            continue
        (a if t else b).append(r)
    return a, b


def compare(a, b, ycols):
    out = {}
    diff = False
    for name, at in ycols:
        xs = sorted(float(r[at]) for r in a if r[at] != "?")
        ys = sorted(float(r[at]) for r in b if r[at] != "?")
        if len(xs) < 2 or len(ys) < 2:
            out[name] = None
            continue
        s = same(xs, ys)
        out[name] = {"n_a": len(xs), "mean_a": sum(xs) / len(xs),
                     "n_b": len(ys), "mean_b": sum(ys) / len(ys),
                     "same": s}
        if not s:
            diff = True
    return ("DIFFERENT" if diff else "SAME"), out


def main():
    import json
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    head, rows = load(path, only)
    ix = {n: i for i, n in enumerate(head)}
    ycols = [(n, ix[n]) for n in ("Is_LM+", "Is_FE+") if n in ix]
    loc = ix["LOC_method"]

    def big(r):
        v = r[loc]
        if v == "?" or isinstance(v, str):
            return None
        return v > 50

    a, b = split(rows, big)
    named, d1 = compare(a, b, ycols)
    print("LOC_method > 50 (n=%d) vs <= 50 (n=%d)" % (len(a), len(b)))
    for k, v in d1.items():
        print(" ", k, v)
    print("Verdict on 50-line rule:", named)

    coin = "SAME"
    if "coin" in ix:
        ci = ix["coin"]
        a, b = split(rows, lambda r: r[ci] == "heads" if r[ci] in ("heads", "tails") else None)
        coin, d2 = compare(a, b, ycols)
        print("coin heads (n=%d) vs tails (n=%d)" % (len(a), len(b)))
        for k, v in d2.items():
            print(" ", k, v)
        print("Coin check:", coin)

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
