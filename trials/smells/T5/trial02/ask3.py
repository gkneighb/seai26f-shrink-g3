import sys
from ezr import csv, same


def load(path, picks=None):
    it = csv(path)
    header = [str(h) for h in next(it)]
    rows = list(it)
    if picks:
        rows = [rows[i] for i in picks if 0 <= i < len(rows)]
    return header, rows


def compare(rows, pred, idxs, label):
    a = [r for r in rows if pred(r) is True]
    b = [r for r in rows if pred(r) is False]
    print("%s: group A n=%d, group B n=%d" % (label, len(a), len(b)))
    verdict = "SAME"
    for name, k in idxs:
        xs = sorted(r[k] for r in a if isinstance(r[k], (int, float)))
        ys = sorted(r[k] for r in b if isinstance(r[k], (int, float)))
        if len(xs) < 2 or len(ys) < 2:
            print("  %s: too few rows to compare" % name)
            continue
        s = same(xs, ys)
        print("  %s: mean A=%.3f, mean B=%.3f, %s" % (
            name, sum(xs) / len(xs), sum(ys) / len(ys),
            "same" if s else "different"))
        if not s:
            verdict = "DIFFERENT"
    return verdict


def main(argv):
    path = argv[1]
    picks = [int(x) for x in argv[2:]] or None
    header, rows = load(path, picks)
    goals = [(n, header.index(n)) for n in ("Is_LM+", "Is_FE+") if n in header]
    out = {"named": "SAME", "coin": "SAME"}
    if "LOC_method" in header:
        k = header.index("LOC_method")

        def pred(r):
            v = r[k]
            if not isinstance(v, (int, float)):
                return None
            return v > 50
        out["named"] = compare(rows, pred, goals, "LOC_method > 50 vs others")
        print("Verdict: data is %s the senior dev's 50-line rule"
              % ("with" if out["named"] == "DIFFERENT" else "not clearly with"))
    if "coin" in header:
        c = header.index("coin")

        def pred2(r):
            if r[c] == "heads":
                return True
            if r[c] == "tails":
                return False
            return None
        out["coin"] = compare(rows, pred2, goals, "coin heads vs tails (check)")
    import json
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv)
