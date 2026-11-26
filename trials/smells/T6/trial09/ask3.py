import sys, json
from ezr import Tbl, csv, same


def load(path):
    return Tbl(csv(path))


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(sorted(a), sorted(b)) else "DIFFERENT"


def select(argv, n):
    if len(argv) > 2:
        sel = []
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < n:
                    sel.append(k)
        if sel:
            return sel
    return list(range(n))


def compare(t, idx, pred, label_a, label_b):
    gl = [y.at for y in t.cols.y]
    A, B = [], []
    for k in idx:
        r = t.rows[k]
        if any(r[g] == "?" for g in gl):
            continue
        p = pred(r)
        if p is None:
            continue
        (A if p else B).append(r)
    d = {}
    d["disty"] = verdict([t.disty(r) for r in A], [t.disty(r) for r in B])
    for y in t.cols.y:
        d[y.name] = verdict([r[y.at] for r in A], [r[y.at] for r in B])
    print("%s (n=%d) vs %s (n=%d)" % (label_a, len(A), label_b, len(B)))
    for y in t.cols.y:
        ma = sum(r[y.at] for r in A) / len(A) if A else float("nan")
        mb = sum(r[y.at] for r in B) / len(B) if B else float("nan")
        print("  %s rate: %.3f vs %.3f -> %s" % (y.name, ma, mb, d[y.name]))
    print("  combined distance to heaven -> %s" % d["disty"])
    return d["disty"]


def main(argv):
    t = load(argv[1])
    names = t.cols.names
    idx = select(argv, len(t.rows))
    li = names.index("LOC_method")

    def big(r):
        v = r[li]
        if v == "?" or not isinstance(v, (int, float)):
            return None
        return v > 50

    named = compare(t, idx, big, "LOC_method > 50", "LOC_method <= 50")
    coin = "SAME"
    if "coin" in names:
        ci = names.index("coin")

        def heads(r):
            v = r[ci]
            if v == "heads":
                return True
            if v == "tails":
                return False
            return None
        coin = compare(t, idx, heads, "coin=heads", "coin=tails")
    if named == "DIFFERENT":
        print("The data backs the senior dev: long methods differ in smell rates.")
    else:
        print("The data does not show a real difference at the 50-line threshold.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
