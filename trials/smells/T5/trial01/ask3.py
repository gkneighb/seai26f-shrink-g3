import sys
import ezr


def load(path, picks=None):
    it = ezr.csv(path)
    header = [str(h) for h in next(it)]
    rows = list(it)
    if picks:
        rows = [rows[i] for i in picks if 0 <= i < len(rows)]
    return header, rows


def compare(rows, ix, test, goals, label):
    out = {}
    verdict = "SAME"
    for g in goals:
        a, b = [], []
        for r in rows:
            if r[ix[g]] == "?":
                continue
            k = r[ix[g]]
            if isinstance(k, bool):
                k = int(k)
            if not isinstance(k, (int, float)):
                continue
            grp = test(r)
            if grp is None:
                continue
            (a if grp else b).append(k)
        if len(a) < 2 or len(b) < 2:
            print("%s %s: too few rows (%d vs %d)" % (label, g, len(a), len(b)))
            continue
        a.sort()
        b.sort()
        diff = not ezr.same(a, b)
        print("%s %s: group1 n=%d rate=%.3f | group2 n=%d rate=%.3f | cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (
            label, g, len(a), sum(a) / len(a), len(b), sum(b) / len(b),
            ezr.cohen(a, b), ezr.cliffs(a, b), ezr.ks(a, b),
            "DIFFERENT" if diff else "SAME"))
        if diff:
            verdict = "DIFFERENT"
    return verdict


def main():
    path = sys.argv[1]
    picks = [int(x) for x in sys.argv[2:]] or None
    header, rows = load(path, picks)
    ix = {h: i for i, h in enumerate(header)}
    goals = ["Is_LM+", "Is_FE+"]
    loc = ix["LOC_method"]

    def named(r):
        v = r[loc]
        if not isinstance(v, (int, float)):
            return None
        return v > 50

    named_v = compare(rows, ix, named, goals, "LOC>50 vs rest")
    coin_v = "SAME"
    if "coin" in ix:
        c = ix["coin"]
        coin_v = compare(rows, ix, lambda r: r[c] == "heads" if r[c] in ("heads", "tails") else None,
                         goals, "coin heads vs tails")
    if named_v == "DIFFERENT":
        print("Rows over 50 lines differ from the rest in smell rates: the data supports the senior dev.")
    else:
        print("No real difference found: the data does not support the 50-line rule.")
    import json
    print("RESULT " + json.dumps({"named": named_v, "coin": coin_v}))


if __name__ == "__main__":
    main()
